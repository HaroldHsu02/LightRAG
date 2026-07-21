"""
sidecar/__init__.py - LightRAG Sidecar 写入器基础设施

【文件作用】
本包拥有 LightRAG Sidecar 文件格式的可执行规范。
解析引擎（native / mineru / docling）将 IRDoc（中间表示）交给它，
写入器生成符合规范的 *.parsed/ 目录。

【什么是 Sidecar？】
Sidecar 是解析结果的标准化存储格式：
- blocks.jsonl: 文档的内容块（段落、标题等）
- drawings.json: 图片/图表的分析结果
- tables.json: 表格的分析结果
- equations.json: 公式的分析结果

【入口点】
见 lightrag.sidecar.writer.write_sidecar

规范详见: docs/LightRAGSidecarFormat-zh.md
"""

# 导入类型检查工具
from typing import TYPE_CHECKING

# 导入 Sidecar 中间表示（IR）数据结构
from lightrag.sidecar.ir import (
    AssetSpec,
    IRBlock,
    IRDoc,
    IRDrawing,
    IREquation,
    IRPosition,
    IRTable,
)
from lightrag.sidecar.writer import write_sidecar

if TYPE_CHECKING:
    from lightrag.sidecar.backfill import backfill_chunk_sidecars

__all__ = [
    "AssetSpec",
    "IRBlock",
    "IRDoc",
    "IRDrawing",
    "IREquation",
    "IRPosition",
    "IRTable",
    "backfill_chunk_sidecars",
    "write_sidecar",
]


def __getattr__(name: str):
    # Lazily expose ``backfill_chunk_sidecars`` so that merely importing
    # ``lightrag.sidecar`` (for the IR/writer exports) does not pull in
    # ``lightrag.sidecar.backfill`` -> ``lightrag.exceptions`` -> ``httpx``.
    # ``httpx`` only ships with the ``api`` extra, so an eager import would
    # break core installs that just need the writer.
    if name == "backfill_chunk_sidecars":
        from lightrag.sidecar.backfill import backfill_chunk_sidecars

        return backfill_chunk_sidecars
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
