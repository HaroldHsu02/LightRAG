"""
nano_vector_db_impl.py - 基于 NanoVectorDB 的向量存储实现

【文件作用】
本文件实现了 LightRAG 的默认向量存储后端：
用轻量级的 NanoVectorDB 在内存中存储向量，并保存为 JSON 文件。

【什么是向量存储（Vector Storage）？】
向量存储用于保存文本的"数学表示"（一串数字，叫向量/嵌入）。
【什么是嵌入（Embedding）？】
嵌入是把文本转换为一串数字（向量）的过程。
语义相近的文本，其向量在数学空间中也距离较近。
这样就能通过"计算向量距离"来找到语义相似的内容。

【LightRAG 用它存什么？】
- 实体的向量（entities_vdb）
- 关系的向量（relationships_vdb）
- 文本块的向量（chunks_vdb）
这些向量支撑了"语义检索"：用户提问时，找到最相关的内容。

【存储模型】
- 内存中：一个 NanoVectorDB 实例
- 磁盘上：一个 JSON 文件（vdb_<namespace>.json）
- 跨进程同步：通过原子文件写入 + 更新标志实现（与 NetworkX 存储相同）

【并发约束】
1. 每个工作空间只有一个写入者（由管道 busy 标志保证）
2. 只读进程只需最终一致性
"""

import asyncio  # 异步编程库
import base64   # Base64 编码（用于压缩向量的存储）
import os       # 操作系统接口
import zlib     # 压缩库（压缩向量以减小文件体积）
from typing import Any, final  # 类型提示（final 表示不可继承）
from dataclasses import dataclass  # 数据类装饰器
import numpy as np  # 数值计算库（向量是 numpy 数组）
import time  # 时间模块

# 导入原子写入和孤儿临时文件清理
from lightrag.file_atomic import atomic_write, reap_orphan_tmp_files
# 导入工具函数
from lightrag.utils import (
    logger,              # 日志记录器
    compute_mdhash_id,   # 计算 MD5 哈希 ID
    validate_workspace,  # 验证工作空间名（防止路径穿越）
)

# 导入向量存储抽象基类
from lightrag.base import BaseVectorStorage
# 导入默认查询优先级常量
from lightrag.constants import DEFAULT_QUERY_PRIORITY
# 导入 NanoVectorDB 轻量级向量数据库
from nano_vectordb import NanoVectorDB
# 从共享存储导入跨进程同步工具
from .shared_storage import (
    get_namespace_lock,    # 获取命名空间锁
    get_update_flag,       # 获取更新标志
    set_all_update_flags,  # 设置所有进程的更新标志
)


@dataclass
class _PendingNanoDoc:
    """等待延迟嵌入和实体化的缓冲 upsert 记录

    【作用】
    这是一个"待处理"的数据容器。
    插入数据时，先暂存在这里，稍后才批量计算向量并写入。

    【字段说明】
    - record：保存 __id__、__created_at__ 以及元数据字段
      （总是包含 content，即用于计算向量的文本内容）
    - vector：向量，初始为 None，稍后填充
      一旦计算过就会复用，不会重复调用嵌入模型
    """

    record: dict[str, Any]          # 记录数据（含文本内容）
    vector: np.ndarray | None = None  # 向量（稍后计算填充）


@final
@dataclass
class NanoVectorDBStorage(BaseVectorStorage):
    """File-backed vector storage built on the in-memory ``NanoVectorDB``.

    Storage model:
        A single ``NanoVectorDB`` instance lives in process memory; its full
        state is serialized to one JSON file at
        ``working_dir/[workspace/]vdb_<namespace>.json``. That JSON file is
        the **only** cross-process synchronization surface — there is no
        shared memory, no message bus, and no network channel between
        processes. All cross-process visibility is therefore mediated by
        (a) an atomic file write at commit time and (b) a per-namespace
        ``storage_updated`` flag distributed through
        ``lightrag.kg.shared_storage``.

    Concurrency invariants (the code in this file is correct *only* while
    all three hold):
        1. **Single writer per workspace.** The document pipeline's
           ``busy`` / ``destructive_busy`` flags (see ``AGENTS.md``
           *Pipeline concurrency contract*) guarantee that at most one
           process performs ``upsert`` / ``delete`` /
           ``index_done_callback`` at any time. Every other process is
           read-only with respect to this storage.
        2. **Eventual consistency is sufficient.** Read-only processes
           only need to observe the writer's data *after* the writer's
           ``index_done_callback`` completes. Reads that land in the gap
           between a writer's in-memory mutation and its commit may
           legitimately return the pre-update snapshot.
        3. **NanoVectorDB operations are fully synchronous.** Under a
           single-threaded asyncio event loop, ``client.upsert`` /
           ``client.query`` / ``client.delete`` cannot be preempted by
           another coroutine, which gives them implicit mutual exclusion
           over ``self._client.__storage``. This is why the methods below
           don't have to hold ``_storage_lock`` while calling into
           ``client``.

    Cross-process sync protocol:
        Writer side (``index_done_callback``):
            1. Atomically write the in-memory state to disk
               (``atomic_write`` swaps a tmp file into place).
            2. Call ``set_all_update_flags`` to flip every process's
               ``storage_updated`` flag (including the writer's own).
            3. Immediately reset the writer's own flag to ``False`` so
               the next call to ``_get_client`` does not trigger a
               self-reload of the data this process just wrote.
        Reader side (any method that goes through ``_get_client``):
            1. Inside ``_storage_lock``, observe
               ``storage_updated.value is True``.
            2. **Fully reload** ``self._client`` from disk — NanoVectorDB
               has no incremental sync API, so the entire JSON file is
               re-parsed and a fresh in-memory matrix is rebuilt.
            3. Reset the reader's own flag to ``False`` so concurrent
               coroutines in the same process don't double-reload.

    Lock scope:
        ``_storage_lock`` is a per-``(namespace, workspace)`` keyed lock
        spanning both intra-process coroutines and inter-process workers.
        It only wraps the *reload* and *commit* critical sections, not
        every ``client.xxx`` call. Operating on ``client`` outside the
        lock is safe today *because of invariant (3)* — if either premise
        is ever broken (e.g. ``client.xxx`` is moved to a thread pool, or
        NanoVectorDB is swapped for an async vector library), the lock
        scope must be widened to cover the mutation/read itself.

    Non-pipeline write paths:
        The pipeline's ``busy`` gate serializes ``upsert`` / ``delete`` /
        ``index_done_callback`` called from the document ingestion and
        purge flows. The following entry points are **not** serialized by
        the pipeline gate and must be guarded externally:
            * ``drop`` — currently gated by the API layer (the
              ``/documents/clear`` endpoint takes the pipeline busy
              reservation before invoking it).
            * ``delete_entity`` / ``delete_entity_relation`` — currently
              not exposed in the WebUI. If you wire them up to a new
              caller, that caller must arrange single-writer
              serialization the same way the pipeline does.

    Deferred-embedding protocol:
        ``upsert`` does **not** call the embedding model. It only buffers a
        ``_PendingNanoDoc`` (content-bearing record + ``vector=None``) in the
        minimal ``self._pending_upserts`` area, overwriting any prior pending
        doc for the same id (which also clears a temp vector a previous
        ``get_vectors_by_ids`` may have cached). The model is called once per
        id at flush time (``_flush_pending_locked``), so repeated upserts of
        the same id — and many small upsert calls — embed only once. See
        issue #2785 and the ``OpenSearchVectorDBStorage`` equivalent.

        Embedding runs **inside ``_storage_lock``** during the flush (not in
        ``upsert``): under the single-writer invariant this keeps the content
        used for embedding consistent with the record written to disk and
        prevents a destructive op from interleaving between embed and write.
        The lock is non-reentrant, so ``_flush_pending_locked`` requires the
        caller to already hold it and operates on ``self._client`` directly
        (never through ``_get_client``).

        Reads are read-your-writes: ``get_by_id`` / ``get_by_ids`` /
        ``get_vectors_by_ids`` consult ``_pending_upserts`` first.
        ``get_vectors_by_ids`` lazily embeds a pending doc on demand and
        caches the vector back for the next flush. ``query`` and
        ``client_storage`` see only data already materialized into
        ``self._client`` — unflushed pending data is intentionally not
        queryable. A flush failure (embedding error, count mismatch, or save
        IO error) raises through ``index_done_callback``; the pending buffer
        is preserved, and if only the save failed ``_client_dirty`` stays
        ``True`` so a subsequent ``finalize`` retries the save.
    """

    def __post_init__(self):
        """数据类初始化后的设置（构造文件路径并创建客户端）

        【什么是 __post_init__？】
        这是 dataclass 的特殊方法，在自动生成的 __init__ 之后调用，
        用于执行额外的初始化逻辑。
        """
        # 验证工作空间名，防止路径穿越攻击
        validate_workspace(self.workspace)
        # 验证嵌入函数是否有效
        self._validate_embedding_func()
        # 初始化基本属性
        self._client = None          # NanoVectorDB 实例（稍后创建）
        self._storage_lock = None    # 存储锁
        self.storage_updated = None  # 跨进程更新标志

        # 从全局配置读取向量数据库参数，如果没有则用默认值
        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        # 获取余弦相似度阈值（用于过滤检索结果）
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            # 必须指定阈值，否则报错
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold

        working_dir = self.global_config["working_dir"]  # 获取工作目录
        if self.workspace:
            # 有工作空间：将工作空间加入路径（数据隔离）
            workspace_dir = os.path.join(working_dir, self.workspace)
            self.final_namespace = f"{self.workspace}_{self.namespace}"
        else:
            # 无工作空间：直接使用工作目录
            self.final_namespace = self.namespace
            self.workspace = ""
            workspace_dir = working_dir

        # 创建目录
        os.makedirs(workspace_dir, exist_ok=True)
        # 构造 JSON 文件路径，如 vdb_chunks.json
        self._client_file_name = os.path.join(
            workspace_dir, f"vdb_{self.namespace}.json"
        )

        # 嵌入批次大小（一次调用嵌入模型处理多少条文本）
        self._max_batch_size = self.global_config["embedding_batch_num"]

        # 清理上次崩溃可能遗留的孤儿临时文件
        reap_orphan_tmp_files(self._client_file_name, self.workspace or "_")

        # 创建 NanoVectorDB 实例（会自动从文件加载已有数据）
            self.embedding_func.embedding_dim,
            storage_file=self._client_file_name,
        )

        # 延迟嵌入的缓冲区：id -> _PendingNanoDoc。
        # 只保存尚未嵌入+实体化到 self._client 的记录；
        # 不会重复已写入客户端的行。由 _flush_pending_locked() 在锁保护下刷新。
        self._pending_upserts: dict[str, _PendingNanoDoc] = {}
        # 当 self._client 有已实体化但尚未成功保存到磁盘的更改时为 True。
        # 这让 finalize 即使在上次刷新清空了缓冲区后仍能重试保存。
        self._client_dirty = False

    async def initialize(self):
        """初始化存储：获取跨进程同步所需的更新标志和存储锁"""
        # 获取更新标志（其他进程提交数据后会设为 True）
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        # 获取存储锁（供其他方法使用）
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )

    def _reload_client_from_disk_locked(self, *, for_write: bool = False) -> bool:
        """如果其他进程提交了更新数据，则从磁盘重新加载客户端

        【前提】调用方必须已经持有 _storage_lock。
        写路径和读路径都会用它，因为延迟 upsert 意味着
        过期的写入者必须把待处理缓冲区合并到最新的磁盘快照，
        而不是直接覆盖或不刷新就返回。

        返回:
            bool: 发生了重载返回 True，否则 False
        """
        # 更新标志为 False，无需重载
        if not self.storage_updated.value:
            return False

        log_message = (
            f"[{self.workspace}] Process {os.getpid()} reloading {self.namespace} "
            "due to update by another process"
        )
        # 写路径用警告级别，读路径用信息级别
        if for_write:
            logger.warning(log_message)
        else:
            logger.info(log_message)

        # 重新创建 NanoVectorDB 实例（会从文件重新加载）
        self._client = NanoVectorDB(
            self.embedding_func.embedding_dim,
            storage_file=self._client_file_name,
        )
        # 重置更新标志
        self.storage_updated.value = False
        return True

    async def _get_client(self):
        """返回 NanoVectorDB 实例，必要时从磁盘重新加载

        【这是跨进程同步的核心！】
        所有公开方法都通过这个方法获取 self._client。
        当另一个进程提交了数据并翻转了本进程的更新标志后，
        下一次调用这里就会重新解析整个 JSON 文件，重建 self._client。

        【为什么是全量重载？】
        因为 NanoVectorDB 没有增量同步 API，只能重新解析整个文件。

        返回:
            NanoVectorDB: 最新的客户端实例
        """
        # 在锁保护下检查并重载
        async with self._storage_lock:
            self._reload_client_from_disk_locked()
            return self._client

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """缓冲向量以待延迟嵌入；持久化也是延迟的

        【重要：这里不计算嵌入！】
        每条记录先以 vector=None 缓冲在 self._pending_upserts 中，
        嵌入模型在刷新时才调用（index_done_callback / finalize 期间）。
        这样可以把同一 id 的重复 upsert 和许多小 upsert 调用
        合并为一次嵌入计算，提高效率。

        【持久化时机】
        更改只存在于本进程内存，直到下一次 index_done_callback。
        跨进程读者在那之前看不到这些更改。

        参数:
            data: {id: 字段字典} 的映射
        """
        # 空数据直接返回
        if not data:
            return

        current_time = int(time.time())  # 当前时间戳
        # 构造待处理记录列表：每条含 __id__、创建时间和元数据字段
        pending = [
            (
                k,
                {
                    "__id__": k,                    # 记录 ID
                    "__created_at__": current_time,  # 创建时间
                    # 只保留 meta_fields 中声明的字段（如 content）
                    **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
                },
            )
            for k, v in data.items()
        ]

        # 在锁保护下缓冲，与刷新操作互斥。
        # 同一 id 的新记录会覆盖旧的待处理记录
        # （内容变了就必须重新嵌入）。
        async with self._storage_lock:
            for doc_id, record in pending:
                self._pending_upserts[doc_id] = _PendingNanoDoc(record=record)

    async def _flush_pending_locked(self) -> None:
        """为待处理文档计算嵌入并实体化到 self._client

        【前提】调用方必须已经持有 _storage_lock。
        锁是不可重入的，所以这个辅助方法不会调用 _get_client，
        而是直接操作 self._client。嵌入计算故意在锁内进行。

        【失败处理】
        如果嵌入报错或返回数量不匹配，异常会向上传播，
        _pending_upserts 保持完整以便下次刷新重试；
        不会向 self._client 写入任何内容。
        """
        # 没有待处理数据，直接返回
        if not self._pending_upserts:
            return

        # 快照以保证嵌入列表和写入之间的顺序稳定
        pending_items = list(self._pending_upserts.items())
        # 筛选出还没有向量的记录（需要计算嵌入）
        to_embed = [
            (doc_id, pdoc) for doc_id, pdoc in pending_items if pdoc.vector is None
        ]

        if to_embed:
            # 提取所有需要嵌入的文本内容
            contents = [pdoc.record["content"] for _, pdoc in to_embed]
            # 按批次大小切分（避免一次调用模型处理太多文本）
            batches = [
                contents[i : i + self._max_batch_size]
                for i in range(0, len(contents), self._max_batch_size)
            ]
            logger.info(
                f"[{self.workspace}] {self.namespace} flush: embedding "
                f"{len(to_embed)} vectors in {len(batches)} batch(es) "
                f"(batch_num={self._max_batch_size})"
            )
            try:
                # 并发调用嵌入模型处理所有批次
                # asyncio.gather 同时运行多个异步任务
                embeddings_list = await asyncio.gather(
                    *[
                        self.embedding_func(batch, context="document")
                        for batch in batches
                    ]
                )
            except Exception as e:
                # 嵌入失败，记录错误并重新抛出
                logger.error(
                    f"[{self.workspace}] Error embedding pending vector ops "
                    f"(upserts={len(to_embed)}): {e}"
                )
                raise
            # 把所有批次的结果拼接成一个大数组
            embeddings = np.concatenate(embeddings_list)
            if len(embeddings) != len(to_embed):
                # 数量不匹配会导致向量与记录错误配对，明确报错
                raise RuntimeError(
                    f"[{self.workspace}] embedding is not 1-1 with pending data, "
                    f"{len(embeddings)} != {len(to_embed)}"
                )
            # 把计算出的向量填回对应的待处理文档
            for (_, pdoc), embedding in zip(to_embed, embeddings):
                pdoc.vector = embedding

        # 准备写入客户端的数据列表
        list_data = []
        for _, pdoc in pending_items:
            vector = pdoc.vector
            # 【向量压缩优化】用 Float16 + zlib + Base64 压缩向量以减小存储
            vector_f16 = vector.astype(np.float16)  # 转为半精度浮点（体积减半）
            compressed_vector = zlib.compress(vector_f16.tobytes())  # zlib 压缩
            encoded_vector = base64.b64encode(compressed_vector).decode("utf-8")  # Base64 编码为字符串
            record = pdoc.record
            record["vector"] = encoded_vector   # 压缩后的向量（用于存储）
            record["__vector__"] = vector       # 原始向量（用于计算）
            list_data.append(record)

        # 将数据写入 NanoVectorDB 客户端
        self._client.upsert(datas=list_data)
        self._client_dirty = True  # 标记客户端有未保存的更改

        # 只清除刚刚刷新的条目（快照之后新到的 upsert
        # 会重新设置 vector=None，不能被误删）。
        for doc_id, pdoc in pending_items:
            if self._pending_upserts.get(doc_id) is pdoc:
                del self._pending_upserts[doc_id]

    def _save_to_disk_locked(self) -> None:
        """原子持久化 self._client 并通知其他进程

        【前提】调用方必须已经持有 _storage_lock。
        从 index_done_callback 抽取出来，让 finalize 复用同样的保存+通知流程。
        NanoVectorDB.save() 总是写入实例上的路径，
        所以我们临时把 storage_file 重定向到临时文件，
        让 atomic_write 负责改名；原路径在所有情况下都会恢复。
        """

        def _save_atomic(tmp: str) -> None:
            # 内部函数：把客户端保存到临时文件
            original = self._client.storage_file  # 记住原始路径
            self._client.storage_file = tmp       # 临时指向临时文件
            try:
                self._client.save()  # 保存
            finally:
                # 无论成败都恢复原始路径
                self._client.storage_file = original

        # 原子写入（先写临时文件再改名）
        atomic_write(self._client_file_name, _save_atomic, self.workspace or "_")

    async def query(
        self, query: str, top_k: int, query_embedding: list[float] = None
    ) -> list[dict[str, Any]]:
        """在已实体化到 self._client 的数据上进行相似度搜索

        【这是语义检索的核心！】
        用户提问时，把问题转为向量，
        然后在向量库中找到最相似的 top_k 条内容。

        【注意】缓冲（未刷新）的 upsert 不可搜索——
        只有之前 index_done_callback / finalize 刷新过的行才会被考虑。

        参数:
            query: 查询文本
            top_k: 返回最相似的前 k 条
            query_embedding: 可选的预计算查询向量

        返回:
            list: 相似结果列表，每条含 id、distance（相似度）、created_at
        """
        # 使用提供的向量或计算新向量
        if query_embedding is not None:
            embedding = query_embedding
        else:
            # 在锁外执行嵌入以提高并发性
            # context="query" 表示这是查询（与文档嵌入可能用不同策略）
            embedding = await self.embedding_func(
                [query], context="query", _priority=DEFAULT_QUERY_PRIORITY
            )  # 查询用更高优先级
            embedding = embedding[0]  # 取第一个（唯一）结果

        client = await self._get_client()  # 获取最新客户端
        # 调用 NanoVectorDB 的相似度查询
        results = client.query(
            query=embedding,
            top_k=top_k,
            better_than_threshold=self.cosine_better_than_threshold,  # 相似度阈值过滤
        )
        # 整理结果格式：去掉 vector 字段，重命名字段
        results = [
            {
                # 复制除 vector 外的所有字段
                **{k: v for k, v in dp.items() if k != "vector"},
                "id": dp["__id__"],              # 记录 ID
                "distance": dp["__metrics__"],   # 相似度分数
                "created_at": dp.get("__created_at__"),  # 创建时间
            }
            for dp in results
        ]
        return results

    @property
    async def client_storage(self):
        """返回 NanoVectorDB.__storage 的活引用

        【注意】返回的字典是 NanoVectorDB 在 upsert/delete 时
        原地修改的同一个对象。调用方不能在可能再次进入
        _get_client 的 await 之间保留这个引用：
        重载会把 self._client 换成新实例，
        使持有的引用指向旧的（过期的）存储。
        """
        client = await self._get_client()
        # 访问私有属性 __storage（名称改写后为 _NanoVectorDB__storage）
        return getattr(client, "_NanoVectorDB__storage")

    async def delete(self, ids: list[str]):
        """删除指定 ID 的向量

        【持久化】更改仅在内存中；跨进程可见需要随后的 index_done_callback。

        参数:
            ids: 要删除的向量 ID 列表
        """
        try:
            # 持有锁，让"取消待处理+客户端删除"成为单个临界区。
            # 直接操作 self._client（锁不可重入，不调用 _get_client）。
            async with self._storage_lock:
                # 写路径重载（确保基于最新数据删除）
                self._reload_client_from_disk_locked(for_write=True)

                # 从待处理缓冲区移除这些 ID
                for doc_id in ids:
                    self._pending_upserts.pop(doc_id, None)

                # 记录删除前的数量
                before_count = len(self._client)

                # 从客户端删除
                self._client.delete(ids)

                # 计算实际删除的数量
                after_count = len(self._client)
                deleted_count = before_count - after_count
                if deleted_count:
                    self._client_dirty = True  # 有删除，标记为脏

            logger.debug(
                f"[{self.workspace}] Successfully deleted {deleted_count} vectors from {self.namespace}"
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error while deleting vectors from {self.namespace}: {e}"
            )

    async def delete_entity(self, entity_name: str) -> None:
        """删除与单个实体名关联的向量

        【持久化】更改仅在内存中；跨进程可见需要随后的 index_done_callback。

        【缓冲区语义】
        先删除已实体化的客户端数据；只有成功后才弹出匹配的待处理 upsert。
        如果已实体化删除报错，待处理缓冲区保持完整，异常被重新抛出，
        让调用方可以在 index_done_callback 刷新半清理的缓冲区之前短路。

        参数:
            entity_name: 实体名称
        """
        try:
            # 根据实体名计算实体 ID（加 ent- 前缀的 MD5 哈希）
            entity_id = compute_mdhash_id(entity_name, prefix="ent-")
            logger.debug(
                f"[{self.workspace}] Attempting to delete entity {entity_name} with ID {entity_id}"
            )

            async with self._storage_lock:
                # 写路径重载（基于最新数据）
                self._reload_client_from_disk_locked(for_write=True)

                # 先处理已实体化的数据，失败时保留待处理缓冲区供调用方重试。
                if self._client.get([entity_id]):
                    # 实体存在，删除它
                    self._client.delete([entity_id])
                    self._client_dirty = True
                    deleted = True
                else:
                    deleted = False

                # 已实体化删除成功后，安全地取消该实体的缓冲 upsert。
                pending_cancelled = (
                    self._pending_upserts.pop(entity_id, None) is not None
                )

            # 记录删除结果日志
            if deleted or pending_cancelled:
                logger.debug(
                    f"[{self.workspace}] Successfully deleted entity {entity_name}"
                )
            else:
                logger.debug(
                    f"[{self.workspace}] Entity {entity_name} not found in storage"
                )
        except Exception as e:
            logger.error(f"[{self.workspace}] Error deleting entity {entity_name}: {e}")
            raise

    async def delete_entity_relation(self, entity_name: str) -> None:
        """删除与指定实体相关的所有关系向量

        【作用】
        当一个实体被删除时，与它相连的所有关系也应该被删除。
        这个方法找出所有 src_id 或 tgt_id 等于该实体的关系并删除。

        【持久化】更改仅在内存中；跨进程可见需要随后的 index_done_callback。

        参数:
            entity_name: 实体名称
        """
        try:
            async with self._storage_lock:
                # 写路径重载（基于最新数据）
                self._reload_client_from_disk_locked(for_write=True)

                # 先处理已实体化的数据，失败时保留待处理缓冲区供调用方重试。
                # 用 .get() 访问 src_id/tgt_id，让没有这些键的行静默不匹配。
                storage = getattr(self._client, "_NanoVectorDB__storage")
                # 找出所有与该实体相关的关系 ID
                ids_to_delete = [
                    dp["__id__"]
                    for dp in storage["data"]
                    if dp.get("src_id") == entity_name      # 作为源实体
                    or dp.get("tgt_id") == entity_name      # 或作为目标实体
                ]
                if ids_to_delete:
                    self._client.delete(ids_to_delete)  # 删除这些关系
                    self._client_dirty = True

                # 已实体化删除成功后，清理匹配的缓冲 upsert，
                # 避免后续刷新重新插入刚删除的关系。
                pending_ids = [
                    doc_id
                    for doc_id, pdoc in self._pending_upserts.items()
                    if pdoc.record.get("src_id") == entity_name
                    or pdoc.record.get("tgt_id") == entity_name
                ]
                for doc_id in pending_ids:
                    del self._pending_upserts[doc_id]

            # 记录总共删除了多少关系
            total = len(pending_ids) + len(ids_to_delete)
            if total:
                logger.debug(
                    f"[{self.workspace}] Deleted {total} relations for {entity_name}"
                )
            else:
                logger.debug(
                    f"[{self.workspace}] No relations found for entity {entity_name}"
                )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error deleting relations for {entity_name}: {e}"
            )
            raise  # 重新抛出异常

    async def drop_pending_index_ops(self) -> None:
        """在中止的批次中丢弃缓冲的 upsert

        【作用】
        只丢弃待处理缓冲区；已经实体化到 self._client 的记录不会被回滚。

        【为什么不完全回滚？】
        管道把每个文件作为原子单位：中止会标记文档为 FAILED，
        下次运行时整个文件会被重新处理。因为 upsert 用确定性 ID
        （实体名/关系/块哈希）作为键，重新处理会幂等地覆盖这些向量，
        所以最终状态是一样的。
        """
        # 如果锁还未初始化，直接清空缓冲区
        if self._storage_lock is None:
            self._pending_upserts.clear()
            return
        # 在锁保护下清空待处理缓冲区
        async with self._storage_lock:
            self._pending_upserts.clear()

    async def index_done_callback(self) -> bool:
        """刷新延迟嵌入，提交到磁盘，并通知其他进程

        【这是写入者的"提交点"！】
        按顺序执行：
        1. 如果其他进程先提交了，重载最新磁盘快照（保留本进程的待处理缓冲区）
        2. _flush_pending_locked 为所有缓冲的 upsert 计算嵌入并实体化到客户端
        3. _save_to_disk_locked 原子写入磁盘
        4. set_all_update_flags 通知所有进程，然后重置自己的标志

        任何失败都会通过 _insert_done 显式暴露，让调用方中止文档批次。

        返回:
            bool: 成功路径总是返回 True
        """
        async with self._storage_lock:
            # 写路径重载（合并其他进程的更新）
            self._reload_client_from_disk_locked(for_write=True)

            # 刷新+保存在失败时都会报错（嵌入不匹配/保存 IO 错误）。
            # 异常会传出锁，让 _insert_done 中止批次。
            await self._flush_pending_locked()  # 计算嵌入并实体化
            self._save_to_disk_locked()         # 原子保存到磁盘
            # 通知所有进程数据已更新
            await set_all_update_flags(self.namespace, workspace=self.workspace)
            self.storage_updated.value = False  # 重置自己的标志，避免自我重载
            self._client_dirty = False          # 清除脏标志
            return True

    @staticmethod
    def _format_record(dp: dict[str, Any]) -> dict[str, Any]:
        """把存储/待处理记录整理为公开的读取结果格式

        【作用】去掉内部的 vector 字段，重命名 id 和 created_at 字段。
        """
        return {
            # 复制除 vector 和 __vector__ 外的所有字段
            **{k: v for k, v in dp.items() if k not in ("vector", "__vector__")},
            "id": dp.get("__id__"),              # 记录 ID
            "created_at": dp.get("__created_at__"),  # 创建时间
        }

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """根据 ID 获取向量数据（支持读取自己未刷新的写入）

        【读己之写（read-your-writes）】
        即使数据还在缓冲区未刷新，也能读取到。

        参数:
            id: 向量的唯一标识

        返回:
            dict | None: 找到返回向量数据，否则 None
        """
        # 先检查待处理缓冲区（读己之写）
        async with self._storage_lock:
            pending = self._pending_upserts.get(id)
            if pending is not None:
                return self._format_record(pending.record)

        # 缓冲区没有，再查已实体化的客户端
        client = await self._get_client()
        result = client.get([id])
        if result:
            return self._format_record(result[0])
        return None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """根据多个 ID 获取向量数据（读己之写），保持顺序

        参数:
            ids: 唯一标识列表

        返回:
            list: 找到的向量数据对象列表
        """
        # 空列表直接返回
        if not ids:
            return []

        # 读己之写：从待处理区服务缓冲的 upsert，
        # 只对其余 ID 查询已实体化的客户端。
        result_map: dict[str, dict[str, Any]] = {}  # 结果映射
        remaining: list[str] = []  # 还需要查客户端的 ID
        async with self._storage_lock:
            for requested_id in ids:
                pending = self._pending_upserts.get(requested_id)
                if pending is not None:
                    # 在缓冲区找到
                    result_map[str(requested_id)] = self._format_record(pending.record)
                else:
                    # 不在缓冲区，稍后查客户端
                    remaining.append(requested_id)

        # 查询剩余的 ID
        if remaining:
            client = await self._get_client()
            for dp in client.get(remaining):
                if not dp:
                    continue
                record = self._format_record(dp)
                key = record.get("id")
                if key is not None:
                    result_map[str(key)] = record

        return [result_map.get(str(requested_id)) for requested_id in ids]

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """根据 ID 获取向量（读己之写），只返回 ID 和向量

        【两种情况】
        - 缓冲的 upsert：延迟计算向量（并缓存回待处理文档，
          下次刷新时复用而不是重新嵌入）
        - 已实体化的行：解码存储的压缩向量

        参数:
            ids: 唯一标识列表

        返回:
            dict: ID 到向量的映射，格式 {id: [向量值], ...}
        """
        # 空列表直接返回空字典
        if not ids:
            return {}

        vectors_dict: dict[str, list[float]] = {}  # 结果字典
        remaining: list[str] = []  # 需要查客户端的 ID
        async with self._storage_lock:
            to_embed: list[tuple[str, _PendingNanoDoc]] = []  # 需要计算嵌入的
            for requested_id in ids:
                pending = self._pending_upserts.get(requested_id)
                if pending is None:
                    # 不在缓冲区，稍后查客户端
                    remaining.append(requested_id)
                elif pending.vector is not None:
                    # 已有向量，直接转为列表
                    vectors_dict[requested_id] = pending.vector.astype(
                        np.float32
                    ).tolist()
                else:
                    # 在缓冲区但无向量，需要计算嵌入
                    to_embed.append((requested_id, pending))

            # 为需要的记录计算嵌入
            if to_embed:
                contents = [pdoc.record["content"] for _, pdoc in to_embed]
                # 按批次切分
                batches = [
                    contents[i : i + self._max_batch_size]
                    for i in range(0, len(contents), self._max_batch_size)
                ]
                # 并发计算嵌入
                embeddings_list = await asyncio.gather(
                    *[
                        self.embedding_func(batch, context="document")
                        for batch in batches
                    ]
                )
                embeddings = np.concatenate(embeddings_list)
                # 检查数量是否匹配
                if len(embeddings) != len(to_embed):
                    raise RuntimeError(
                        f"[{self.workspace}] embedding is not 1-1 with pending data, "
                        f"{len(embeddings)} != {len(to_embed)}"
                    )
                for (requested_id, pdoc), embedding in zip(to_embed, embeddings):
                    # 把向量缓存回去，下次刷新时复用
                    pdoc.vector = embedding
                    vectors_dict[requested_id] = embedding.astype(np.float32).tolist()

        # 查询剩余的已实体化记录
        if remaining:
            client = await self._get_client()
            for result in client.get(remaining):
                if result and "vector" in result and "__id__" in result:
                    # 【解压向量】Base64 解码 + zlib 解压 + Float16 转 Float32
                    decoded = base64.b64decode(result["vector"])  # Base64 解码
                    decompressed = zlib.decompress(decoded)       # zlib 解压
                    vector_f16 = np.frombuffer(decompressed, dtype=np.float16)  # 转为半精度数组
                    vector_f32 = vector_f16.astype(np.float32).tolist()  # 转为单精度列表
                    vectors_dict[result["__id__"]] = vector_f32

        return vectors_dict

    async def drop(self) -> dict[str, str]:
        """删除所有向量数据并重新初始化客户端

        【危险操作！】
        这个方法会：
        1. 删除向量数据库存储文件（如果存在）
        2. 重新初始化向量数据库客户端
        3. 设置更新标志通知其他进程
        4. 更改立即持久化到磁盘

        【调用约定】
        drop 是破坏性操作，本类不会对其做串行化保护。
        调用方必须持有管道 busy 预留（/documents/clear 端点会这样做）。

        返回:
            dict[str, str]: 操作状态和消息
            - 成功: {"status": "success", "message": "data dropped"}
            - 失败: {"status": "error", "message": "<错误详情>"}
        """
        try:
            async with self._storage_lock:
                # 连同数据一起丢弃缓冲（未刷新）的 upsert
                self._pending_upserts.clear()

                # 删除存储文件（如果存在）
                if os.path.exists(self._client_file_name):
                    os.remove(self._client_file_name)

                # 重新创建空的 NanoVectorDB 客户端
                self._client = NanoVectorDB(
                    self.embedding_func.embedding_dim,
                    storage_file=self._client_file_name,
                )
                self._client_dirty = False  # 清除脏标志

                # 通知其他进程数据已更新
                await set_all_update_flags(self.namespace, workspace=self.workspace)
                # 重置自己的更新标志，避免自我重载
                self.storage_updated.value = False

                logger.info(
                    f"[{self.workspace}] Process {os.getpid()} drop {self.namespace}(file:{self._client_file_name})"
                )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping {self.namespace}: {e}")
            return {"status": "error", "message": str(e)}

    async def finalize(self):
        """关闭前刷新所有缓冲的 upsert 并持久化（安全网）

        【作用】
        通常 index_done_callback 已经清空了待处理缓冲区并同步到磁盘，
        但有两种情况来到这里还有工作要做：

        - 【只有待处理 upsert】（之前没有 index_done_callback）：
          刷新并保存。先重载以便过期进程在合并待处理缓冲区前
          获取其他写入者的提交。
        - 【未保存的已实体化更改】（_client_dirty=True）：
          之前的 index_done_callback 刷新了待处理数据但保存失败。
          跳过重载（重载会丢失这些已实体化但未保存的行），只重试保存。

        刷新/保存失败会向上传播；部分刷新的缓冲区会被保留以供未来重试。
        """
        async with self._storage_lock:
            # 没有待处理数据也没有脏数据，无事可做
            if not self._pending_upserts and not self._client_dirty:
                return
            if self._pending_upserts:
                # 只有当 self._client 没有未持久化数据时才重载。
                # 脏客户端携带上次 index_done_callback 成功刷新但未保存的行；
                # 重载会静默丢失它们。
                if not self._client_dirty:
                    self._reload_client_from_disk_locked(for_write=True)
                await self._flush_pending_locked()  # 刷新待处理数据
            self._save_to_disk_locked()  # 保存到磁盘
            # 通知其他进程
            await set_all_update_flags(self.namespace, workspace=self.workspace)
            self.storage_updated.value = False  # 重置自己的标志
            self._client_dirty = False          # 清除脏标志
