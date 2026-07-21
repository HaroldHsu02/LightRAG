"""原生解析器基类 —— 本地解析引擎的共享模板

【文件作用】
本文件定义了所有"原生"（本地、进程内）解析器的共享模板。
原生解析器不需要外部服务，完全在本地 Python 进程中运行。

【模板方法模式】
NativeParserBase.parse() 固定了本地解析的通用流程：

    1. 解析源文件路径 + 验证文件存在
    2. 计算输出目录（parsed_dir / asset_dir）
    3. 清理旧目录 + 创建新目录
    4. 在线程中执行 extract()（提取内容）
    5. 调用 build_ir()（构建中间表示）
    6. 写入 sidecar 文件（结构化存储）
    7. 持久化到 full_docs 存储
    8. 归档源文件

子类只需要实现两个钩子方法：
- extract(): 从文件中提取内容块（同步，在线程中运行）
- build_ir(): 将内容块构建为中间表示（IRDoc）

【当前子类】
- NativeDocxParser: 解析 .docx 文件
- 未来可能添加: xlsx/pptx/md 解析器
"""

# ==================== 导入依赖 ====================
from __future__ import annotations  # 支持新式类型注解

import asyncio   # 异步编程（用于在线程中运行同步代码）
import shutil    # 文件操作（删除目录树）
import time      # 时间戳
from abc import abstractmethod  # 抽象方法装饰器
from pathlib import Path        # 跨平台路径操作
from typing import TYPE_CHECKING, Any  # 类型提示

# LightRAG 文档格式常量
from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG
# 解析器基类和上下文/结果类型
from lightrag.parser.base import BaseParser, ParseContext, ParseResult

# 只在类型检查时导入 IRDoc（避免循环导入）
if TYPE_CHECKING:
    from lightrag.sidecar.ir import IRDoc


# ==================== 原生解析器基类 ====================


class NativeParserBase(BaseParser):
    """原生解析器基类 —— 本地文件解析的共享模板

    【模板方法模式】
    这个类使用"模板方法"设计模式：
    - parse() 方法定义了固定的解析流程（模板）
    - extract() 和 build_ir() 是留给子类实现的"钩子"
    这样所有原生解析器都遵循相同的流程，只需实现具体步骤。

    【类比】
    就像做菜的食谱：
    1. 准备食材（resolve + validate）  ← 模板固定
    2. 切菜（extract）              ← 子类实现（切丝/切片/切块）
    3. 组装（build_ir）             ← 子类实现
    4. 装盘（write_sidecar）        ← 模板固定
    """

    # sidecar 写入时的图片路径风格
    # "with_prefix": 带前缀的完整路径（新引擎默认）
    # "basename_only": 只用文件名（docx 保持旧版兼容）
    sidecar_path_style: str = "with_prefix"
    # 空内容错误消息的前缀标签
    empty_content_label: str = "Native"

    # --- 引擎私有钩子（子类可重写） ----------------------------------------

    def validate_source(self, source: Path, file_path: str) -> None:
        """验证源文件是否有效（默认：必须是存在的文件）

        【作用】
        在开始解析前检查源文件是否存在。
        子类可以重写此方法添加额外验证（如检查文件格式）。

        参数:
            source: 源文件的磁盘路径
            file_path: 原始文件路径（用于错误消息）

        异常:
            FileNotFoundError: 文件不存在或不是文件时抛出
        """
        # 检查文件是否存在且是文件（不是目录）
        if not (source.exists() and source.is_file()):
            raise FileNotFoundError(
                f"{self.engine_name} source file not found: {source}"
            )

    # 【抽象方法】子类必须实现以下两个方法

    @abstractmethod
    def extract(
        self, source: Path, *, parsed_dir: Path, asset_dir: Path, base_name: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """从源文件中提取内容块（同步方法，在线程中运行）

        【这是子类必须实现的核心方法】
        负责将文件内容解析为结构化的"内容块"列表。
        例如对于 .docx 文件，每个段落、表格、图片都是一个内容块。

        【为什么是同步的？】
        文件解析是 CPU 密集型操作（不是网络 I/O），
        所以用同步方法 + asyncio.to_thread() 在线程池中运行，
        避免阻塞事件循环。

        参数:
            source: 源文件路径
            parsed_dir: 解析产物输出目录（已创建）
            asset_dir: 资源文件目录（图片等，已创建）
            base_name: 文档基本名称（不含扩展名）

        返回:
            tuple: (内容块列表, 警告信息, 元数据)
        """
        ...  # 抽象方法，由子类实现

    @abstractmethod
    def build_ir(
        self,
        blocks: list[dict[str, Any]],
        *,
        document_name: str,
        asset_dir_name: str,
        metadata: dict[str, Any],
    ) -> "IRDoc": ...
    # build_ir: 将内容块构建为中间表示（IRDoc）
    # IRDoc 是 LightRAG 内部的标准文档格式，用于写入 sidecar 文件

    def surface_warnings(
        self, warnings: dict[str, Any], source: Path
    ) -> dict[str, Any] | None:
        """将解析警告映射为结果字段（可选重写）

        【作用】
        子类可以重写此方法，将解析过程中的警告信息
        转换为 ParseResult 中的 parse_warnings 字段。
        默认返回 None（不报告警告）。
        """
        return None

    # --- 模板方法（固定流程，子类不需要重写） -------------------------

    async def parse(self, ctx: ParseContext) -> ParseResult:
        """解析一个文档（模板方法 —— 固定流程）

        【这是原生解析的核心流程】
        步骤：
        1. 解析源文件路径并验证
        2. 计算输出目录
        3. 清理旧目录 + 创建新目录
        4. 在线程中执行 extract()（提取内容）
        5. 构建中间表示（IRDoc）
        6. 写入 sidecar 文件
        7. 持久化到 full_docs 存储
        8. 归档源文件
        9. 返回解析结果

        参数:
            ctx: 解析上下文（包含 LightRAG 实例、文档 ID、文件路径等）

        返回:
            ParseResult: 解析结果对象
        """
        # 延迟导入（避免循环导入）
        from lightrag.sidecar import write_sidecar  # sidecar 文件写入器
        from lightrag.utils_pipeline import (
            make_lightrag_doc_content,  # 构造 LightRAG 文档内容格式
            sidecar_uri_for,            # 生成 sidecar 文件的 URI
        )

        # === 步骤 1: 解析源文件路径并验证 ===
        rs = ctx.resolve(self.engine_name)  # 解析出 source_path, document_name, parsed_dir
        source = rs.source_path             # 源文件的磁盘路径
        self.validate_source(source, ctx.file_path)  # 验证文件存在

        # === 步骤 2: 计算输出目录 ===
        document_name = rs.document_name    # 规范化的文档名称
        base_name = Path(document_name).stem or document_name  # 不含扩展名的基本名
        parsed_dir = rs.parsed_dir          # 解析产物目录
        asset_dir = parsed_dir / f"{base_name}.blocks.assets"  # 资源目录（图片等）

        # === 步骤 3: 清理旧目录 + 创建新目录 + 执行提取 ===
        def _extract_sync():
            """同步提取函数（在线程中运行）

            先清理旧的解析目录（可能是上次失败的残留），
            然后创建新目录，最后调用子类的 extract() 方法。
            """
            # 删除旧的解析目录（如果存在）
            # 因为 parsed_artifact_dir_for 为每个源文件生成唯一目录，
            # 所以这里只会删除同一文件的上次尝试残留
            if parsed_dir.exists():
                shutil.rmtree(parsed_dir)  # 递归删除目录树
            # 创建新的解析目录和资源目录
            parsed_dir.mkdir(parents=True, exist_ok=True)   # parents=True 自动创建父目录
            asset_dir.mkdir(parents=True, exist_ok=True)
            # 调用子类的 extract() 方法执行实际提取
            return self.extract(
                source, parsed_dir=parsed_dir, asset_dir=asset_dir, base_name=base_name
            )

        # === 步骤 4: 在线程中执行同步提取 ===
        # 【asyncio.to_thread()】
        # 将同步（阻塞）函数放到线程池中运行，
        # 这样不会阻塞异步事件循环，其他文档可以继续处理。
        try:
            blocks, warnings, metadata = await asyncio.to_thread(_extract_sync)
        except BaseException:
            # 提取失败：回滚（删除已创建的部分目录）
            if parsed_dir.exists():
                shutil.rmtree(parsed_dir, ignore_errors=True)
            raise  # 重新抛出异常，让上层处理

        # === 步骤 5: 检查提取结果 ===
        if not blocks:
            # 提取结果为空：清理目录并报错
            if parsed_dir.exists():
                shutil.rmtree(parsed_dir, ignore_errors=True)
            raise ValueError(
                f"{self.empty_content_label} parser returned empty content "
                f"for {ctx.file_path}"
            )

        # === 步骤 6: 构建中间表示（IRDoc） ===
        # 将解析警告转换为结果字段
        parse_warnings = self.surface_warnings(warnings, source)
        # 调用子类的 build_ir() 将内容块构建为标准 IRDoc 格式
        ir = self.build_ir(
            blocks,
            document_name=document_name,
            asset_dir_name=asset_dir.name,  # 资源目录名称
            metadata=metadata,              # 文档元数据
        )

        # === 步骤 7: 写入 sidecar 文件 ===
        # sidecar 是解析结果的结构化存储格式（JSON + 资源文件）
        parsed_data = write_sidecar(
            ir,
            parsed_dir=parsed_dir,
            doc_id=ctx.doc_id,
            engine=self.engine_name,
            clean_parsed_dir=False,  # 不清理目录（资源文件已预创建）
            block_drawing_path_style=self.sidecar_path_style,  # 图片路径风格
        )

        # === 步骤 8: 持久化到 full_docs 存储 ===
        # 将解析结果写入 LightRAG 的文档存储
        await ctx.rag._persist_parsed_full_docs(
            ctx.doc_id,
            {
                "content": make_lightrag_doc_content(parsed_data["content"]),  # 格式化内容
                "file_path": ctx.file_path,           # 原始文件路径
                "parse_format": FULL_DOCS_FORMAT_LIGHTRAG,  # 解析格式标识
                "sidecar_location": sidecar_uri_for(parsed_dir),  # sidecar 文件位置
                "parse_engine": self.engine_name,     # 使用的解析引擎
                "update_time": int(time.time()),      # 更新时间戳
            },
        )

        # === 步骤 9: 归档源文件 ===
        await ctx.archive_source(str(source))

        # === 步骤 10: 返回解析结果 ===
        return ParseResult(
            doc_id=ctx.doc_id,                          # 文档 ID
            file_path=ctx.file_path,                    # 文件路径
            parse_format=FULL_DOCS_FORMAT_LIGHTRAG,     # 解析格式
            content=parsed_data["content"],             # 解析出的文本内容
            blocks_path=parsed_data["blocks_path"],     # 内容块文件路径
            parse_engine=self.engine_name,              # 解析引擎名称
            parse_warnings=parse_warnings,              # 解析警告（可能为 None）
        )
