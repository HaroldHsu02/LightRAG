"""用于注册表调度解析的共享调试 LightRAG 替身

【文件作用】
本文件提供一个最小的 LightRAG "替身"（stand-in）加上一个
确定性的 datetime 垫片（shim），被以下共享：
- 统一解析器调试 CLI（lightrag/parser/cli.py）
- 黄金样本重生成脚本（scripts/regen_native_docx_golden.py）
- 字节等价黄金测试（tests/parser/docx/test_native_docx_golden.py）

【什么是替身/垫片？】
测试时不想启动完整的 LightRAG（需要 LLM、数据库等），
所以做一个只提供必要功能的"假对象"，让解析器能跑起来。
就像拍电影用的道具枪，看着像真枪但不会真的发射。

每个引擎都以相同方式驱动——get_parser(engine).parse(
ParseContext(rag, ...))——而 ParseContext 读取相同的 rag
表面（_persist_parsed_full_docs、_resolve_source_file_for_parser、
self.full_docs、self.doc_status），所以一个替身覆盖所有
引擎——当解析器增加新依赖时，扩展这个模块而不是
在每个调用点复制粘贴并行桩。
"""

# 支持新式类型注解语法
from __future__ import annotations

from datetime import datetime, timezone  # 日期时间（用于冻结时间）
from typing import Any  # 类型提示


class DebugFullDocs:
    """内存中的 full_docs 垫片——捕获持久化的记录

    【作用】
    模拟 full_docs 存储，但只是把数据存在内存字典里，
    不真的写磁盘。解析器调用 upsert 时数据被捕获，
    测试可以检查解析结果。
    """

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}  # 内存存储字典

    async def upsert(self, payload: dict[str, Any]) -> None:
        """异步更新/插入记录（合并到内存字典）"""
        self.data.update(payload)

    async def get_by_id(self, doc_id: str) -> Any:
        """异步按 ID 获取记录"""
        return self.data.get(doc_id)

    async def index_done_callback(self) -> None:
        """索引完成回调（内存存储无需做事）"""
        return None


class DebugDocStatus:
    """空操作的 doc_status 垫片——parse_* 方法从不读写它

    【作用】
    解析器不需要文档状态存储，但 ParseContext 可能引用它，
    所以提供一个什么都不做的假对象避免报错。
    """

    async def get_by_id(self, doc_id: str) -> Any:
        """按 ID 获取（总是返回 None）"""
        return None

    async def upsert(self, data: dict[str, Any]) -> None:
        """更新/插入（什么都不做）"""
        return None


def build_debug_rag():
    """构建一个最小的 LightRAG 替身，暴露解析器读取的内容

    【作用】
    创建一个"假 LightRAG 对象"，只提供解析器需要的几个方法和
    存储，这样调试解析器时不需要启动完整的 LightRAG。

    LightRAG 的导入故意放在函数内部：延迟导入避免了这个
    辅助函数在包初始化期间加载时的循环导入（解析器 CLI 在
    lightrag 本身完全绑定之前就解析 lightrag.parser.debug）。

    解析器通过 get_parser(engine).parse(ParseContext(rag, ...))
    驱动（CLI / 黄金测试 / 重生成脚本）。ParseContext 从交给
    它的 rag 读取这些——每个条目都必须由这个替身提供：

    - **方法**（从 LightRAG 重新绑定）：
        - ``_persist_parsed_full_docs(doc_id, payload)`` —— 异步；
          接触 self.full_docs。
        - ``_resolve_source_file_for_parser(file_path)`` —— 返回
          磁盘源路径。这里桩为恒等函数，因为 CLI/测试
          馈送的是已解析的路径。
    - **存储**：
        - ``self.full_docs.upsert(...)`` / ``.get_by_id(...)`` /
          ``.index_done_callback()`` —— DebugFullDocs 覆盖这三者。
        - ``self.doc_status.get_by_id(...)`` / ``.upsert(...)`` ——
          DebugDocStatus 覆盖这两者。

    当解析器对交给 ParseContext 的 rag 增加新依赖时，扩展
    这个替身（并更新上面的列表）而不是在调用点复制粘贴并行桩。

    返回:
        _DebugRag: 最小 LightRAG 替身实例
    """
    from lightrag import LightRAG  # 延迟导入避免循环导入

    class _DebugRag:
        # 直接复用 LightRAG 的持久化方法（绑定到本类）
        _persist_parsed_full_docs = LightRAG._persist_parsed_full_docs

        def __init__(self) -> None:
            self.full_docs = DebugFullDocs()    # 内存 full_docs 替身
            self.doc_status = DebugDocStatus()  # 空操作 doc_status 替身

        def _resolve_source_file_for_parser(self, file_path: str) -> str:
            """恒等函数：直接返回传入路径（已是解析好的）"""
            return file_path

    return _DebugRag()  # 返回替身实例


# 冻结的时间点（2026-01-01 UTC），保证测试输出可重现
_FROZEN_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FrozenDateTime(datetime):
    """固定 datetime.now，让 write_sidecar 盖上确定性时间戳

    【作用】
    继承 datetime 但重写 now() 方法，总是返回固定时间。
    这样测试生成的文件时间戳总是一样的，可以逐字节比较。

    【为什么要冻结时间？】
    如果每次测试用真实当前时间，输出文件每次都不一样，
    就无法和预期的"黄金样本"比较。冻结时间保证可重现性。
    """

    @classmethod
    def now(cls, tz=None):  # noqa: D401
        """重写 now()：总是返回冻结时间（可选转换时区）"""
        return _FROZEN_NOW if tz is None else _FROZEN_NOW.astimezone(tz)
