"""
json_kv_impl.py - 基于 JSON 文件的键值（KV）存储实现

【文件作用】
本文件实现了 LightRAG 的默认键值存储后端：
将数据以 JSON 文件的形式保存在磁盘上。

【什么是键值存储（KV Storage）？】
键值存储就像一个大字典：每个"键"（key）对应一个"值"（value）。
LightRAG 用它存储：
- 完整文档内容（full_docs）
- 文本块（text_chunks）
- LLM 响应缓存（llm_response_cache）

【跨进程共享模型】
这个实现与其他存储后端不同：
- 其他后端（如 NanoVectorDB）：每个进程有自己的内存副本，通过重新加载文件同步
- 本类：所有进程共享同一个内存字典（多进程模式下用 multiprocessing.Manager）
  任何进程的修改立即对所有进程可见，无需重新加载。

【磁盘文件的作用】
磁盘上的 JSON 文件仅用于持久化（程序重启后恢复数据），
不是日常读写的主要途径。
"""

import os  # 操作系统接口（文件路径、目录创建）
from dataclasses import dataclass  # 数据类装饰器
from typing import Any, final  # 类型提示（final 表示不可继承）

# 导入 KV 存储抽象基类
from lightrag.base import (
    BaseKVStorage,
)
# 导入孤儿临时文件清理函数（原子写入可能遗留临时文件）
from lightrag.file_atomic import reap_orphan_tmp_files
# 导入工具函数
from lightrag.utils import (
    _cooperative_yield,    # 协作式让出（避免长时间占用事件循环）
    load_json,             # 加载 JSON 文件
    logger,                # 日志记录器
    validate_workspace,    # 验证工作空间名（防止路径穿越）
    write_json,            # 写入 JSON 文件（原子写入）
)
# 导入存储未初始化异常
from lightrag.exceptions import StorageNotInitializedError
# 从共享存储模块导入跨进程同步工具
from .shared_storage import (
    get_namespace_data,        # 获取命名空间共享数据
    get_namespace_lock,        # 获取命名空间锁
    get_data_init_lock,        # 获取数据初始化全局锁
    get_update_flag,           # 获取更新标志
    set_all_update_flags,      # 设置所有进程的更新标志
    clear_all_update_flags,    # 清除所有进程的更新标志
    try_initialize_namespace,  # 尝试初始化命名空间（只有一个进程成功）
)


@final
@dataclass
class JsonKVStorage(BaseKVStorage):
    """JSON-file-backed KV storage with **shared in-memory state across processes**.

    This class uses a *fundamentally different* cross-process model from
    ``NanoVectorDBStorage`` / ``FaissVectorDBStorage`` / ``NetworkXStorage``
    (which keep one in-memory copy per process and reconcile via file
    reloads). Compare carefully before changing either side.

    Storage model:
        ``self._data`` is **not** a per-process dict — it is the value
        returned by ``get_namespace_data(namespace, workspace=...)``, i.e.
        a reference into ``shared_storage._shared_dicts``. In multi-
        process mode this is a ``multiprocessing.Manager().dict()`` proxy
        that every worker sees the **same instance** of; in single-
        process mode it degrades to a plain ``dict``. Either way, a
        mutation in any process is *immediately* visible to every other
        process — there is no reload needed.

        The on-disk file at
        ``working_dir/[workspace/]kv_store_<namespace>.json`` exists for
        durability only. It is the source of truth at startup and the
        target of ``index_done_callback`` flushes, but is **not** part of
        the steady-state read/write path.

    First-time load (``initialize``):
        ``try_initialize_namespace`` is a global init lock that returns
        ``True`` to exactly one process per ``(namespace, workspace)``.
        That process reads the JSON file and populates ``self._data``
        under ``_storage_lock``. Other processes skip the load — they
        will see the data through the same shared ``self._data`` proxy.

    Cross-process sync protocol (note: reversed semantics vs file-backed
    classes):
        Anyone writing (``upsert`` / ``delete`` / ``drop``):
            1. Mutate ``self._data`` under ``_storage_lock`` (same lock,
               same dict, all processes see the change immediately).
            2. Call ``set_all_update_flags`` to mark **every** process's
               ``storage_updated`` flag ``True``. Here ``True`` means
               *"there is dirty data that still needs to be flushed"*,
               not *"there is fresher data on disk that I need to
               reload"* as in the file-backed implementations.
        Commit (``index_done_callback``):
            1. Under ``_storage_lock``, if ``storage_updated.value`` is
               ``True``, snapshot ``self._data`` and write it to disk
               via ``write_json`` (atomic).
            2. ``clear_all_update_flags`` — wipe every process's flag
               back to ``False``. Because the in-memory state is already
               consistent across processes, there is nothing for the
               *other* processes to do; the clear is just a
               "the dirty data has been persisted" signal.

    Lock scope:
        ``_storage_lock`` is a per-``(namespace, workspace)`` keyed lock
        spanning intra-process coroutines **and** inter-process workers.
        Unlike the file-backed classes (which only lock reload/commit
        critical sections), this class **holds the lock over every
        ``self._data`` access** — read or write — because the underlying
        ``Manager().dict()`` is not free-threaded across processes.

        Two places intentionally do work outside the lock for latency
        reasons:
            * ``upsert`` performs its per-key timestamp prep loop inside
              the lock but yields to the event loop via
              ``_cooperative_yield`` between keys (safe: ``NamespaceLock``
              is non-reentrant, so siblings blocked on it stay blocked).
            * ``JsonDocStatusStorage.upsert`` prepares its caller-supplied
              dict outside the lock (it only mutates the input, not the
              shared store).

    Who can write:
        Pipeline ``busy`` still serializes the document ingest / purge
        flows, but the *file-flush trigger* is symmetric: any process
        whose ``storage_updated.value`` is ``True`` when
        ``index_done_callback`` fires will perform the write. In a
        single-writer pipeline this is always the same process; if you
        ever permit multiple writers, two processes may race to flush
        the same in-memory state — that race is safe (both flush the
        same shared dict, ``write_json`` is atomic per file) but
        wasteful, and the ``clear_all_update_flags`` after each flush
        means subsequent re-flushes are no-ops.

    Caveats vs file-backed implementations:
        * **No reload path.** If something writes to the on-disk file
          out of band, this class will not pick it up until restart.
          The file is only ever written by ``index_done_callback`` and
          read once in ``initialize``.
        * **No ``_get_*`` entry method.** Adding one would be wrong —
          there's nothing to "get fresher than" since the in-memory
          state is already the shared, authoritative view.
        * **``write_json`` may sanitize.** If sanitization happens, the
          on-disk JSON differs from what was in memory; the callback
          re-reads the cleaned file back into ``self._data`` under the
          same lock so the shared view stays consistent with disk.

    Non-pipeline write paths:
        * ``drop`` — destructive, **not** serialized by this storage
          class. Currently gated by the API layer
          (``/documents/clear``); any new caller must hold the pipeline
          ``busy`` reservation.
        * ``upsert`` / ``delete`` invoked from non-pipeline admin flows
          (cache management, etc.) — safe under the shared-lock model,
          but consumers should still respect the pipeline gate to avoid
          interleaving with batched ingest work.
    """

    def __post_init__(self):
        """数据类初始化后的设置（构造文件路径）

        【什么是 __post_init__？】
        这是 dataclass 的特殊方法，在自动生成的 __init__ 之后调用，
        用于执行额外的初始化逻辑。
        """
        # 验证工作空间名，防止路径穿越攻击（如 workspace="../../etc"）
        validate_workspace(self.workspace)
        working_dir = self.global_config["working_dir"]  # 获取工作目录
        if self.workspace:
            # 有工作空间：将工作空间加入路径（实现数据隔离）
            workspace_dir = os.path.join(working_dir, self.workspace)
        else:
            # 无工作空间：直接使用工作目录
            workspace_dir = working_dir
            self.workspace = ""

        # 创建目录（exist_ok=True 表示已存在也不报错）
        os.makedirs(workspace_dir, exist_ok=True)
        # 构造 JSON 文件路径，如 kv_store_full_docs.json
        self._file_name = os.path.join(workspace_dir, f"kv_store_{self.namespace}.json")
        self._data = None            # 共享数据字典（稍后初始化）
        self._storage_lock = None    # 存储锁（稍后初始化）
        self.storage_updated = None  # 更新标志（稍后初始化）

        # 清理可能遗留的孤儿临时文件（上次崩溃可能留下）
        reap_orphan_tmp_files(self._file_name, self.workspace or "_")

    async def initialize(self):
        """初始化存储：绑定共享字典，首次初始化时从磁盘加载

        【工作流程】
        1. 获取命名空间锁和更新标志
        2. 在全局初始化锁保护下，尝试初始化命名空间
        3. 只有第一个进程（try_initialize_namespace 返回 True）会读取 JSON 文件
        4. 其他进程跳过读取，因为它们通过共享字典能看到同样的数据

        【为什么只有一个进程读文件？】
        因为所有进程共享同一个内存字典，
        只要一个进程把文件数据加载进去，
        其他进程就能立即看到，无需重复读取。
        """
        # 获取命名空间锁（保护共享数据的读写）
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )
        # 获取更新标志（标记是否有脏数据需要刷盘）
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        # 在全局初始化锁保护下执行（防止多进程同时初始化）
        async with get_data_init_lock():
            # 尝试初始化命名空间：只有一个进程会返回 True
            need_init = await try_initialize_namespace(
                self.namespace, workspace=self.workspace
            )
            # 获取共享数据字典（所有进程共享同一个实例）
            self._data = await get_namespace_data(
                self.namespace, workspace=self.workspace
            )
            if need_init:
                # 只有第一个进程需要读取 JSON 文件
                loaded_data = load_json(self._file_name) or {}
                async with self._storage_lock:
                    # 如果是缓存命名空间，迁移旧版缓存结构
                    if self.namespace.endswith("_cache"):
                        loaded_data = await self._migrate_legacy_cache_structure(
                            loaded_data
                        )

                    # 将加载的数据填充到共享字典
                    self._data.update(loaded_data)
                    data_count = len(loaded_data)

                    # 记录加载日志
                    logger.info(
                        f"[{self.workspace}] Process {os.getpid()} KV load {self.namespace} with {data_count} records"
                    )

    async def index_done_callback(self) -> None:
        """将脏数据刷新到磁盘，并清除所有脏标志

        【作用】
        这是共享内存协议的"提交点"。
        当一批操作完成后，调用这个方法将内存数据保存到磁盘。

        【工作流程】
        1. 检查本进程的更新标志，如果为 False 则无事可做
        2. 将共享字典快照为普通 dict（避免 JSON 编码器处理代理对象出错）
        3. 用 write_json 原子写入磁盘
        4. 如果写入时进行了数据清理，重新加载清理后的数据
        5. 清除所有进程的脏标志（表示数据已持久化）
        """
        async with self._storage_lock:
            # 检查是否有脏数据需要刷盘
            if self.storage_updated.value:
                # 如果是 Manager.dict 代理，转为普通 dict
                data_dict = (
                    dict(self._data) if hasattr(self._data, "_getvalue") else self._data
                )

                # 计算数据条数
                data_count = len(data_dict)

                logger.debug(
                    f"[{self.workspace}] Process {os.getpid()} KV writting {data_count} records to {self.namespace}"
                )

                # 写入 JSON 文件，并检查是否进行了数据清理
                needs_reload = write_json(data_dict, self._file_name)

                # 如果数据被清理过，重新加载清理后的数据以保持内存与磁盘一致
                if needs_reload:
                    logger.info(
                        f"[{self.workspace}] Reloading sanitized data into shared memory for {self.namespace}"
                    )
                    cleaned_data = load_json(self._file_name)
                    if cleaned_data is not None:
                        self._data.clear()       # 清空共享字典
                        self._data.update(cleaned_data)  # 重新填充清理后的数据

                # 清除所有进程的脏标志（表示数据已保存）
                await clear_all_update_flags(self.namespace, workspace=self.workspace)

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """根据 ID 获取单条记录

        参数:
            id: 记录的唯一标识

        返回:
            dict | None: 记录数据（包含时间戳和 _id），不存在返回 None
        """
        async with self._storage_lock:  # 在锁保护下读取共享数据
            result = self._data.get(id)
            if result:
                # 创建副本，避免调用方修改影响原始数据
                result = dict(result)
                # 确保时间字段存在（旧数据可能没有，提供默认值 0）
                result.setdefault("create_time", 0)
                result.setdefault("update_time", 0)
                # 确保 _id 字段包含干净的 ID
                result["_id"] = id
            return result

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """根据多个 ID 批量获取记录

        参数:
            ids: ID 列表

        返回:
            list: 记录列表，不存在的 ID 对应位置为 None
        """
        async with self._storage_lock:  # 在锁保护下读取
            results = []
            for id in ids:
                data = self._data.get(id, None)
                if data:
                    # 创建副本（字典推导式浅拷贝）
                    result = {k: v for k, v in data.items()}
                    # 确保时间字段存在
                    result.setdefault("create_time", 0)
                    result.setdefault("update_time", 0)
                    # 确保 _id 字段正确
                    result["_id"] = id
                    results.append(result)
                else:
                    # 不存在，添加 None 占位（保持与输入 ids 的位置对应）
                    results.append(None)
            return results

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """过滤出尚未存储的键

        【作用】
        给定一组键，返回其中"还没有被存储"的键。
        常用于去重：插入前检查哪些文档是新的。

        参数:
            keys: 要检查的键集合

        返回:
            set: 不存在于存储中的键集合
        """
        async with self._storage_lock:
            # 集合差集：输入的键 - 已存在的键 = 不存在的键
            return set(keys) - set(self._data.keys())

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """插入或更新 KV 记录到共享内存，并标记所有进程为脏

        【什么是 upsert？】
        upsert = update + insert 的组合词。
        如果键已存在就更新，不存在就插入。

        【两个副作用】
        1. 为每条记录打上时间戳（create_time/update_time/_id），
           然后更新共享字典。因为是共享内存，所有进程立即可见。
        2. 设置所有进程的更新标志为 True（表示有脏数据需要刷盘）。

        【持久化时机】
        实际写入磁盘被延迟到下一次 index_done_callback
        （管道在每批处理完后调用）。

        参数:
            data: {键: 值字典} 的映射
        """
        if not data:
            return  # 空数据，直接返回

        import time  # 导入时间模块

        current_time = int(time.time())  # 获取当前 Unix 时间戳（秒）

        logger.debug(
            f"[{self.workspace}] Inserting {len(data)} records to {self.namespace}"
        )
        # 检查存储是否已初始化
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonKVStorage")
        async with self._storage_lock:
            # 根据键是否已存在添加时间戳。
            # 循环需要读取 self._data，所以必须在锁内执行。
            for i, (k, v) in enumerate(data.items(), start=1):
                # 对于 text_chunks 命名空间，确保 llm_cache_list 字段存在
                if self.namespace.endswith("text_chunks"):
                    if "llm_cache_list" not in v:
                        v["llm_cache_list"] = []  # 初始化为空列表

                # 根据键是否已存在添加时间戳
                if k in self._data:  # 键已存在，只更新 update_time
                    v["update_time"] = current_time
                else:  # 新键，同时设置 create_time 和 update_time
                    v["create_time"] = current_time
                    v["update_time"] = current_time

                v["_id"] = k  # 记录 ID
                # 协作式让出事件循环（避免长时间占用，提高并发响应）
                await _cooperative_yield(i)

            # 将数据更新到共享字典（所有进程立即可见）
            self._data.update(data)
            # 设置所有进程的脏标志（表示有数据需要刷盘）
            await set_all_update_flags(self.namespace, workspace=self.workspace)

    async def delete(self, ids: list[str]) -> None:
        """从共享内存删除记录；如果有删除则标记所有进程为脏

        【逻辑】
        在锁保护下逐个删除 ID。只有真正删除了至少一个键，
        才设置脏标志（避免无意义的删除操作产生脏状态）。

        参数:
            ids: 要删除的文档 ID 列表
        """
        async with self._storage_lock:
            any_deleted = False  # 是否有实际删除
            for doc_id in ids:
                # pop 删除并返回，不存在则返回 None
                result = self._data.pop(doc_id, None)
                if result is not None:
                    any_deleted = True

            # 只有真正删除了数据才标记为脏
            if any_deleted:
                await set_all_update_flags(self.namespace, workspace=self.workspace)

    async def is_empty(self) -> bool:
        """检查存储是否为空

        返回:
            bool: 存储没有数据返回 True，否则 False
        """
        async with self._storage_lock:
            return len(self._data) == 0

    async def drop(self) -> dict[str, str]:
        """清空共享内存并立即持久化空状态

        【危险操作！】
        这个方法会删除所有数据。调用方必须持有管道 busy 预留
        （/documents/clear 端点会这样做），
        否则可能与正在运行的文档管道冲突，丢失数据。

        【工作流程】
        1. 清空共享字典（所有进程立即可见）
        2. 设置所有进程的脏标志
        3. 同步调用 index_done_callback 将空状态刷盘

        返回:
            dict[str, str]: 操作状态和消息
            - 成功: {"status": "success", "message": "data dropped"}
            - 失败: {"status": "error", "message": "<错误详情>"}
        """
        try:
            async with self._storage_lock:
                self._data.clear()  # 清空共享字典
                await set_all_update_flags(self.namespace, workspace=self.workspace)

            await self.index_done_callback()
            logger.info(
                f"[{self.workspace}] Process {os.getpid()} drop {self.namespace}"
            )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping {self.namespace}: {e}")
            return {"status": "error", "message": str(e)}

    async def _migrate_legacy_cache_structure(self, data: dict) -> dict:
        """Migrate legacy nested cache structure to flattened structure

        Args:
            data: Original data dictionary that may contain legacy structure

        Returns:
            Migrated data dictionary with flattened cache keys (sanitized if needed)
        """
        from lightrag.utils import generate_cache_key

        # Early return if data is empty
        if not data:
            return data

        # Check first entry to see if it's already in new format
        first_key = next(iter(data.keys()))
        if ":" in first_key and len(first_key.split(":")) == 3:
            # Already in flattened format, return as-is
            return data

        migrated_data = {}
        migration_count = 0

        for key, value in data.items():
            # Check if this is a legacy nested cache structure
            if isinstance(value, dict) and all(
                isinstance(v, dict) and "return" in v for v in value.values()
            ):
                # This looks like a legacy cache mode with nested structure
                mode = key
                for cache_hash, cache_entry in value.items():
                    cache_type = cache_entry.get("cache_type", "extract")
                    flattened_key = generate_cache_key(mode, cache_type, cache_hash)
                    migrated_data[flattened_key] = cache_entry
                    migration_count += 1
            else:
                # Keep non-cache data or already flattened cache data as-is
                migrated_data[key] = value

        if migration_count > 0:
            logger.info(
                f"[{self.workspace}] Migrated {migration_count} legacy cache entries to flattened structure"
            )
            # Persist migrated data immediately and check if sanitization was applied
            needs_reload = write_json(migrated_data, self._file_name)

            # If data was sanitized during write, reload cleaned data
            if needs_reload:
                logger.info(
                    f"[{self.workspace}] Reloading sanitized migration data for {self.namespace}"
                )
                cleaned_data = load_json(self._file_name)
                if cleaned_data is not None:
                    return cleaned_data  # Return cleaned data to update shared memory

        return migrated_data

    async def finalize(self):
        """On shutdown, flush ``*_cache`` namespaces to disk.

        Cache namespaces are routinely written to during query/extract
        without triggering an immediate ``index_done_callback`` (caches
        churn fast and the pipeline doesn't always end at a natural
        commit point). This hook ensures whatever dirty cache state is
        in shared memory at process exit gets persisted, so the next
        run can pick it up.

        Non-cache namespaces don't need this — their writes already
        flow through pipeline-driven ``_insert_done()`` commits.
        """
        if self.namespace.endswith("_cache"):
            await self.index_done_callback()
