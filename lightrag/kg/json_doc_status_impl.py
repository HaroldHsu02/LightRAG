"""
json_doc_status_impl.py - 基于 JSON 文件的文档状态存储实现

【文件作用】
本文件实现了 LightRAG 的默认文档状态存储后端：
跟踪每个文档的处理状态（待处理/处理中/已完成/失败）。

【什么是文档状态存储（Doc Status Storage）？】
当文档被插入 LightRAG 时，需要跟踪它的处理进度：
- PENDING（待处理）：刚上传，等待处理
- PROCESSING（处理中）：正在提取实体和关系
- PROCESSED（已完成）：成功构建知识图谱
- FAILED（失败）：处理出错
这个存储就像文档的"进度跟踪表"。

【跨进程共享模型】
与 JsonKVStorage 相同：所有进程共享同一个内存字典，
任何进程的修改立即对所有进程可见。
磁盘 JSON 文件仅用于持久化。
"""

from dataclasses import dataclass  # 数据类装饰器
import os  # 操作系统接口
from typing import Any, Union, final  # 类型提示

# 导入文档状态相关的类型定义和抽象基类
from lightrag.base import (
    DocProcessingStatus,  # 文档处理状态数据结构
    DocStatus,            # 文档状态枚举（PENDING/PROCESSING/PROCESSED/FAILED）
    DocStatusStorage,     # 文档状态存储抽象基类
)
# 导入孤儿临时文件清理
from lightrag.file_atomic import reap_orphan_tmp_files
# 导入工具函数
from lightrag.utils import (
    _cooperative_yield,    # 协作式让出事件循环
    load_json,             # 加载 JSON 文件
    logger,                # 日志记录器
    validate_workspace,    # 验证工作空间名
    write_json,            # 写入 JSON 文件（原子写入）
    get_pinyin_sort_key,   # 获取拼音排序键（中文文件名排序）
)
# 导入存储未初始化异常
from lightrag.exceptions import StorageNotInitializedError
# 从共享存储导入跨进程同步工具
from .shared_storage import (
    get_namespace_data,        # 获取命名空间共享数据
    get_namespace_lock,        # 获取命名空间锁
    get_data_init_lock,        # 获取数据初始化全局锁
    get_update_flag,           # 获取更新标志
    set_all_update_flags,      # 设置所有进程的更新标志
    clear_all_update_flags,    # 清除所有进程的更新标志
    try_initialize_namespace,  # 尝试初始化命名空间
)


@final
@dataclass
class JsonDocStatusStorage(DocStatusStorage):
    """JSON-file-backed document-status storage, sharing memory across processes.

    Uses the **same shared-memory + dirty-flag protocol** as
    ``JsonKVStorage`` — see that class's docstring for the canonical
    description of:
        * how ``self._data`` is a cross-process
          ``multiprocessing.Manager().dict()`` proxy obtained via
          ``get_namespace_data``;
        * how ``try_initialize_namespace`` ensures exactly one process
          reads the JSON file on first init;
        * how ``set_all_update_flags`` marks dirty state (semantics
          *reversed* from the file-backed classes
          ``NanoVectorDBStorage`` / ``FaissVectorDBStorage`` /
          ``NetworkXStorage``);
        * how ``index_done_callback`` flushes and calls
          ``clear_all_update_flags``;
        * why ``_storage_lock`` wraps **every** ``self._data`` access
          (not just commit / reload).

    Differences from ``JsonKVStorage`` (in this class only):
        * ``upsert`` calls ``index_done_callback`` synchronously after
          mutating shared memory, so doc-status changes hit disk
          immediately rather than being deferred to the pipeline's
          batched ``_insert_done()``. Rationale: doc-status is the
          recovery anchor for the ingest pipeline — if the process
          crashes after an in-memory upsert but before the next batch
          commit, the doc must still be visible as PENDING/PROCESSING
          on restart. The other writes (``delete``, ``drop``) follow
          the standard deferred-commit pattern.
        * Pre-upsert preparation (``chunks_list`` default) runs
          *outside* the lock because it only mutates the caller-
          supplied dict, not the shared store.
        * Read methods are richer (``get_docs_by_status`` /
          ``get_docs_by_track_id`` / ``get_docs_paginated`` /
          ``get_doc_by_file_path`` / etc.), but they all follow the
          same "acquire ``_storage_lock``, scan ``self._data``, copy
          values out before returning" template.

    Non-pipeline write paths:
        * ``drop`` — destructive, **not** serialized; the caller must
          hold the pipeline ``busy`` reservation (the
          ``/documents/clear`` endpoint does this).
    """

    def __post_init__(self):
        # Reject path traversal before using workspace in a file path
        validate_workspace(self.workspace)
        working_dir = self.global_config["working_dir"]
        if self.workspace:
            # Include workspace in the file path for data isolation
            workspace_dir = os.path.join(working_dir, self.workspace)
        else:
            # Default behavior when workspace is empty
            workspace_dir = working_dir
            self.workspace = ""

        os.makedirs(workspace_dir, exist_ok=True)  # 创建目录
        # 构造 JSON 文件路径
        self._file_name = os.path.join(workspace_dir, f"kv_store_{self.namespace}.json")
        self._data = None            # 共享数据字典
        self._storage_lock = None    # 存储锁
        self.storage_updated = None  # 更新标志

        # 清理可能遗留的孤儿临时文件
        reap_orphan_tmp_files(self._file_name, self.workspace or "_")

    async def initialize(self):
        """绑定共享命名空间字典，首次初始化时从磁盘加载

        与 JsonKVStorage.initialize 相同的协议：
        全局初始化锁（try_initialize_namespace）选出一个进程读取 JSON 文件
        到共享的 self._data；其他进程跳过读取，看到同一个共享字典。
        """
        # 获取命名空间锁
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )
        # 获取更新标志
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        # 在全局初始化锁保护下执行
        async with get_data_init_lock():
            # 检查是否需要初始化（必须在 get_namespace_data 之前）
            need_init = await try_initialize_namespace(
                self.namespace, workspace=self.workspace
            )
            # 获取共享数据字典
            self._data = await get_namespace_data(
                self.namespace, workspace=self.workspace
            )
            if need_init:
                # 只有第一个进程读取 JSON 文件
                loaded_data = load_json(self._file_name) or {}
                async with self._storage_lock:
                    self._data.update(loaded_data)  # 填充共享字典
                    logger.info(
                        f"[{self.workspace}] Process {os.getpid()} doc status load {self.namespace} with {len(loaded_data)} records"
                    )

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """返回需要处理的键（不在存储中的）

        参数:
            keys: 要检查的键集合

        返回:
            set: 不存在于存储中的键集合
        """
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")
        async with self._storage_lock:
            # 集合差集：输入的键 - 已存在的键
            return set(keys) - set(self._data.keys())

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """根据多个 ID 获取文档状态（保持顺序）

        参数:
            ids: ID 列表

        返回:
            list: 状态数据列表，不存在的 ID 对应位置为 None
        """
        ordered_results: list[dict[str, Any] | None] = []
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")
        async with self._storage_lock:
            for id in ids:
                data = self._data.get(id, None)
                if data:
                    ordered_results.append(data.copy())  # 复制避免修改原数据
                else:
                    ordered_results.append(None)  # 不存在，None 占位
        return ordered_results

    async def get_status_counts(self) -> dict[str, int]:
        """获取每种状态的文档数量

        返回:
            dict: {状态名: 数量} 的映射
        """
        # 初始化所有状态的计数为 0
        counts = {status.value: 0 for status in DocStatus}
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")
        async with self._storage_lock:
            # 遍历所有文档，统计每种状态的数量
            for doc in self._data.values():
                counts[doc["status"]] += 1
        return counts

    async def get_docs_by_status(
        self, status: DocStatus
    ) -> dict[str, DocProcessingStatus]:
        """获取指定状态的所有文档

        参数:
            status: 要查询的文档状态

        返回:
            dict: {文档ID: 处理状态对象} 的映射
        """
        # 复用 get_docs_by_statuses（传入单元素列表）
        return await self.get_docs_by_statuses([status])

    async def get_docs_by_statuses(
        self, statuses: list[DocStatus]
    ) -> dict[str, DocProcessingStatus]:
        """一次遍历获取匹配任意给定状态的所有文档

        【优化】只获取一次锁、扫描一次内存字典，
        比多次调用 get_docs_by_status() 更高效
        （后者会获取 N 次锁、扫描 N 次数据）。

        参数:
            statuses: 要查询的状态列表

        返回:
            dict: {文档ID: 处理状态对象} 的映射
        """
        # 空列表直接返回空字典
        if not statuses:
            return {}
        # 把状态枚举转为值集合（用于快速查找）
        status_values = {s.value for s in statuses}
        result = {}
        async with self._storage_lock:
            for k, v in self._data.items():
                # 状态不匹配，跳过
                if v["status"] not in status_values:
                    continue
                try:
                    data = v.copy()  # 复制避免修改原数据
                    data.pop("content", None)  # 移除已废弃的 content 字段
                    # 规范化缺失的 file_path
                    if not data.get("file_path"):
                        data["file_path"] = "no-file-path"
                    # 确保新字段存在默认值
                    if "metadata" not in data:
                        data["metadata"] = {}
                    if "error_msg" not in data:
                        data["error_msg"] = None
                    # 构造 DocProcessingStatus 对象
                    result[k] = DocProcessingStatus(**data)
                except (KeyError, TypeError) as e:
                    # 缺少必需字段，记录错误并跳过
                    logger.error(
                        f"[{self.workspace}] Missing required field for document {k}: {e}"
                    )
                    continue
        return result

    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """获取指定 track_id 的所有文档

        【什么是 track_id？】
        track_id 用于跟踪一批相关文档（如同一次上传的多个文件）。

        参数:
            track_id: 跟踪 ID

        返回:
            dict: {文档ID: 处理状态对象} 的映射
        """
        result = {}
        async with self._storage_lock:
            for k, v in self._data.items():
                # 只选择 track_id 匹配的文档
                if v.get("track_id") == track_id:
                    try:
                        # 复制数据避免修改原始数据
                        data = v.copy()
                        # 移除已废弃的 content 字段
                        data.pop("content", None)
                        # 规范化缺失或为空的 file_path
                        if not data.get("file_path"):
                            data["file_path"] = "no-file-path"
                        # 确保新字段存在默认值
                        if "metadata" not in data:
                            data["metadata"] = {}
                        if "error_msg" not in data:
                            data["error_msg"] = None
                        result[k] = DocProcessingStatus(**data)
                    except KeyError as e:
                        logger.error(
                            f"[{self.workspace}] Missing required field for document {k}: {e}"
                        )
                        continue
        return result

    async def index_done_callback(self) -> None:
        """将脏共享内存刷新到磁盘，并清除所有脏标志

        与 JsonKVStorage.index_done_callback 相同的提交协议：
        快照共享字典 → write_json → 如果进行了清理则重载清理后的数据
        → clear_all_update_flags。
        """
        async with self._storage_lock:
            # 检查是否有脏数据需要刷盘
            if self.storage_updated.value:
                # 如果是 Manager.dict 代理，转为普通 dict
                data_dict = (
                    dict(self._data) if hasattr(self._data, "_getvalue") else self._data
                )
                logger.debug(
                    f"[{self.workspace}] Process {os.getpid()} doc status writting {len(data_dict)} records to {self.namespace}"
                )

                # 写入 JSON 并检查是否进行了数据清理
                needs_reload = write_json(data_dict, self._file_name)

                # 如果数据被清理过，重新加载清理后的数据以更新共享内存
                if needs_reload:
                    logger.info(
                        f"[{self.workspace}] Reloading sanitized data into shared memory for {self.namespace}"
                    )
                    cleaned_data = load_json(self._file_name)
                    if cleaned_data is not None:
                        self._data.clear()        # 清空共享字典
                        self._data.update(cleaned_data)  # 重新填充

                # 清除所有进程的脏标志
                await clear_all_update_flags(self.namespace, workspace=self.workspace)

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """插入/更新文档状态记录并【立即持久化】

        【与 JsonKVStorage.upsert 的区别】
        这个方法在结尾同步调用 index_done_callback，
        所以更改在本协程返回前就已刷新到磁盘。

        【为什么要立即持久化？】
        文档状态是摄入管道的恢复锚点——如果进程在内存 upsert 后、
        下次批次提交前崩溃，重启时文档仍须可见为 PENDING/PROCESSING。

        参数:
            data: {文档ID: 状态数据字典} 的映射
        """
        # 空数据直接返回
        if not data:
            return
        logger.debug(
            f"[{self.workspace}] Inserting {len(data)} records to {self.namespace}"
        )
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")
        # 在锁外准备数据：只修改调用方提供的字典值，不修改共享状态。
        for i, (doc_id, doc_data) in enumerate(data.items(), start=1):
            # 确保 chunks_list 字段存在
            if "chunks_list" not in doc_data:
                doc_data["chunks_list"] = []
            # 协作式让出事件循环
            await _cooperative_yield(i)
        async with self._storage_lock:
            # 更新共享字典
            self._data.update(data)
            # 设置所有进程的脏标志
            await set_all_update_flags(self.namespace, workspace=self.workspace)

        # 立即刷新到磁盘
        await self.index_done_callback()

    async def is_empty(self) -> bool:
        """检查存储是否为空

        返回:
            bool: 存储为空返回 True，否则 False

        异常:
            StorageNotInitializedError: 存储未初始化时抛出
        """
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")
        async with self._storage_lock:
            return len(self._data) == 0

    async def get_by_id(self, id: str) -> Union[dict[str, Any], None]:
        """根据 ID 获取单个文档状态

        参数:
            id: 文档 ID

        返回:
            dict | None: 文档状态数据，不存在返回 None
        """
        async with self._storage_lock:
            return self._data.get(id)

    async def get_docs_paginated(
        self,
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
        page: int = 1,
        page_size: int = 50,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> tuple[list[tuple[str, DocProcessingStatus]], int]:
        """分页获取文档（WebUI 文档列表的数据源）

        【什么是分页？】
        文档很多时，不可能一次全部显示，
        所以分成多页，每次只返回一页的数据。

        参数:
            status_filter: 按状态过滤，None 表示所有状态
            status_filters: 多个状态过滤（与 status_filter 二选一）
            page: 页码（从 1 开始）
            page_size: 每页文档数（10-200）
            sort_field: 排序字段（created_at/updated_at/id/file_path）
            sort_direction: 排序方向（asc 升序 / desc 降序）

        返回:
            元组：(（文档ID, 状态对象）列表, 总数)
        """
        # 解析状态过滤值
        status_filter_values = self.resolve_status_filter_values(
            status_filter=status_filter,
            status_filters=status_filters,
        )

        # 验证参数（限制在合理范围）
        if page < 1:
            page = 1
        if page_size < 10:
            page_size = 10
        elif page_size > 200:
            page_size = 200

        # 验证排序字段
        if sort_field not in ["created_at", "updated_at", "id", "file_path"]:
            sort_field = "updated_at"

        # 验证排序方向
        if sort_direction.lower() not in ["asc", "desc"]:
            sort_direction = "desc"

        # JSON 存储需要加载所有数据，在内存中排序/过滤
        all_docs = []

        async with self._storage_lock:
            for doc_id, doc_data in self._data.items():
                # 应用状态过滤
                if (
                    status_filter_values is not None
                    and doc_data.get("status") not in status_filter_values
                ):
                    continue

                try:
                    # 准备文档数据
                    data = doc_data.copy()
                    data.pop("content", None)  # 移除 content 字段
                    if not data.get("file_path"):
                        data["file_path"] = "no-file-path"
                    if "metadata" not in data:
                        data["metadata"] = {}
                    if "error_msg" not in data:
                        data["error_msg"] = None

                    # 构造状态对象
                    doc_status = DocProcessingStatus(**data)

                    # 添加排序键用于排序
                    if sort_field == "id":
                        doc_status._sort_key = doc_id
                    elif sort_field == "file_path":
                        # file_path 用拼音排序以支持中文
                        file_path_value = getattr(doc_status, sort_field, "")
                        doc_status._sort_key = get_pinyin_sort_key(file_path_value)
                    else:
                        doc_status._sort_key = getattr(doc_status, sort_field, "")

                    all_docs.append((doc_id, doc_status))

                except KeyError as e:
                    logger.error(
                        f"[{self.workspace}] Error processing document {doc_id}: {e}"
                    )
                    continue

        # 排序文档
        reverse_sort = sort_direction.lower() == "desc"  # 是否降序
        all_docs.sort(
            key=lambda x: getattr(x[1], "_sort_key", ""), reverse=reverse_sort
        )

        # 从文档中移除临时排序键
        for doc_id, doc in all_docs:
            if hasattr(doc, "_sort_key"):
                delattr(doc, "_sort_key")

        total_count = len(all_docs)  # 总数

        # 应用分页：计算当前页的起止索引
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        paginated_docs = all_docs[start_idx:end_idx]  # 切片取出当前页

        return paginated_docs, total_count

    async def get_all_status_counts(self) -> dict[str, int]:
        """获取所有文档每种状态的数量

        返回:
            dict: 状态名到数量的映射，包含 'all' 总数字段
        """
        counts = await self.get_status_counts()

        # 添加 'all' 字段表示总数
        total_count = sum(counts.values())
        counts["all"] = total_count

        return counts

    async def delete(self, doc_ids: list[str]) -> None:
        """从共享内存删除文档状态记录

        【与 upsert 不同】delete 不会强制立即刷新——
        它遵循标准的延迟提交模式。
        持久化在下一次 index_done_callback 发生。

        只有至少一个键确实存在时才调用 set_all_update_flags
        （避免无意义的删除产生脏状态）。

        参数:
            doc_ids: 要删除的文档 ID 列表
        """
        async with self._storage_lock:
            any_deleted = False  # 是否有实际删除
            for doc_id in doc_ids:
                result = self._data.pop(doc_id, None)  # 删除并返回
                if result is not None:
                    any_deleted = True

            # 只有真正删除了才标记为脏
            if any_deleted:
                await set_all_update_flags(self.namespace, workspace=self.workspace)

    async def get_doc_by_file_path(self, file_path: str) -> Union[dict[str, Any], None]:
        """根据文件路径获取文档

        参数:
            file_path: 要查找的文件路径

        返回:
            dict | None: 找到返回文档数据，否则 None
        """
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")

        async with self._storage_lock:
            # 遍历查找 file_path 匹配的文档
            for doc_id, doc_data in self._data.items():
                if doc_data.get("file_path") == file_path:
                    # 返回完整文档数据
                    return doc_data

        return None

    async def get_doc_by_file_basename(
        self, basename: str
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """查找规范文件名匹配的现有记录

        【说明】调用方负责传入已规范化的文件名。
        存储的 file_path 值由业务层规范化，
        所以这个查找只执行精确匹配。

        参数:
            basename: 规范文件名

        返回:
            (文档ID, 数据) 元组，或 None
        """
        # 空文件名直接返回 None
        if not basename:
            return None
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")

        # unknown_source 是特殊值，不查找
        if basename == "unknown_source":
            return None
        async with self._storage_lock:
            for doc_id, doc_data in self._data.items():
                if doc_data.get("file_path") == basename:
                    return doc_id, doc_data
        return None

    async def get_doc_by_content_hash(
        self, content_hash: str
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """查找 content_hash 字段匹配的现有记录

        【什么是 content_hash？】
        内容哈希是文档内容的"指纹"，用于去重：
        相同内容的文档会有相同的哈希值。

        参数:
            content_hash: 内容哈希值

        返回:
            (文档ID, 数据) 元组，或 None
        """
        if not content_hash:
            return None
        if self._storage_lock is None:
            raise StorageNotInitializedError("JsonDocStatusStorage")

        async with self._storage_lock:
            for doc_id, doc_data in self._data.items():
                if doc_data.get("content_hash") == content_hash:
                    return doc_id, doc_data
        return None

    async def drop(self) -> dict[str, str]:
        """清空共享内存并立即持久化空状态

        【危险操作！】
        这个方法会：
        1. 在锁保护下清空共享 self._data 字典（所有进程立即可见）
        2. set_all_update_flags 让所有进程知道有脏状态待持久化
        3. 同步调用 index_done_callback 将空状态刷新到磁盘并清除脏标志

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
                self._data.clear()  # 清空共享字典
                await set_all_update_flags(self.namespace, workspace=self.workspace)

            # 立即刷新空状态到磁盘
            await self.index_done_callback()
            logger.info(
                f"[{self.workspace}] Process {os.getpid()} drop {self.namespace}"
            )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping {self.namespace}: {e}")
            return {"status": "error", "message": str(e)}
