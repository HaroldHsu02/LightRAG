"""统一解析器契约 —— 原生解析器 + 外部解析器引擎的公共接口定义

【文件作用】
本文件定义了所有文档解析引擎必须遵循的统一接口（契约）。
就像 USB 接口标准让不同品牌的设备都能连接电脑一样，
这个接口让不同类型的解析器（docx、mineru、docling 等）都能被管道统一调用。

【什么是解析器？】
解析器负责将各种格式的文档（如 .docx、.pdf）转换为纯文本，
这样 LightRAG 才能对文本内容进行知识提取和图谱构建。

【支持的解析引擎】
- native: 原生 docx 解析（纯 Python 实现，无需外部服务）
- mineru: MinerU 外部解析服务（通过 HTTP API 调用）
- docling: Docling 外部解析服务（通过 HTTP API 调用）
- legacy: 旧版解析器（兼容老代码）
- reuse/passthrough: 内部格式处理器（复用已解析内容或直接透传）

【设计原则】
1. BaseParser 只包含"行为"（parse 方法和引擎私有钩子）
   能力元数据（支持的文件后缀、队列组、端点需求）放在注册表的 ParserSpec 中
   这样查询能力时不需要导入具体的解析器实现
2. ParseResult.to_dict() 只输出有实际意义的字段
   确保返回的字典与重构前的格式完全兼容

【核心类】
- ResolvedSource: 解析前的文件路径解析结果
- ParseContext: 传递给解析器的上下文信息
- ParseResult: 解析完成后的结构化输出
- BaseParser: 所有解析器的抽象基类（模板）
"""

# ==================== 导入依赖 ====================
# 【基础概念】from __future__ import annotations
# 这行代码让 Python 3.9 也能使用 "str | None" 这样的新式类型注解语法
# 没有它，你需要写 "Optional[str]" 或 "Union[str, None]"
from __future__ import annotations

# ABC = Abstract Base Class（抽象基类）
# 抽象基类就像一个"模板"或"蓝图"，定义了子类必须实现的方法
# abstractmethod 装饰器标记的方法是子类必须实现的
from abc import ABC, abstractmethod
# dataclass 装饰器：自动为类生成 __init__、__repr__ 等方法
# 你只需要声明字段名和类型，Python 自动帮你写构造函数
from dataclasses import dataclass
# Path: 跨平台的文件路径操作类（比字符串拼接更安全）
from pathlib import Path
# TYPE_CHECKING: 只在类型检查工具（如 mypy）运行时为 True
# 用于避免循环导入 —— 运行时不会真正导入，但 IDE 能识别类型
from typing import TYPE_CHECKING, Any

# 【条件导入】只在类型检查时导入 IRDoc，运行时不导入
# 这样可以避免循环导入问题（A 导入 B，B 又导入 A）
if TYPE_CHECKING:
    from lightrag.sidecar.ir import IRDoc  # noqa: F401


# ==================== 数据类定义 ====================
# 【@dataclass 装饰器】
# 使用 @dataclass 后，Python 会自动为类生成：
# - __init__ 构造函数（根据字段自动生成参数）
# - __repr__ 方法（打印时显示所有字段值）
# - __eq__ 方法（比较两个对象是否相等）
# 这样你就不需要手动写这些重复代码了


@dataclass
class ResolvedSource:
    """解析前的文件路径解析结果

    【作用】
    在真正开始解析文档之前，需要先确定三件事：
    1. 源文件在哪里（source_path）
    2. 文档叫什么名字（document_name）
    3. 解析结果存到哪里（parsed_dir）

    这个数据类就是把这三个信息打包在一起，
    所有解析引擎都需要这些信息才能开始工作。
    """

    source_path: Path      # 源文件的完整磁盘路径（如 /data/docs/report.docx）
    document_name: str     # 规范化的文档名称（如 report.docx）
    parsed_dir: Path       # 解析产物的输出目录（如 /data/docs/__parsed__/report.parsed/）


@dataclass
class ParseContext:
    """解析上下文 —— 传递给解析器的所有输入信息

    【作用】
    把解析一个文档需要的所有信息打包成一个对象：
    - LightRAG 实例（提供配置和存储访问）
    - 文档 ID（唯一标识）
    - 文件路径（文档位置）
    - 内容数据（文档的元数据和内容）

    【设计考虑】
    1. 不直接传递 self（LightRAG 实例），而是包装成 ParseContext
       这样解析器不需要知道 LightRAG 的内部结构
    2. 辅助方法使用"延迟导入"（在方法内部 import）
       避免模块之间的循环导入问题

    【什么是延迟导入？】
    通常 import 写在文件顶部，但如果 A 模块导入 B，B 又导入 A，
    就会形成"循环导入"导致错误。解决方法是在函数内部才导入，
    因为函数被调用时，所有模块都已经加载完毕了。
    """

    rag: Any                        # LightRAG 实例（Any 表示任意类型，避免循环导入）
    doc_id: str                     # 文档唯一标识符（如 "doc_abc123"）
    file_path: str                  # 文档文件路径（可能是相对路径或绝对路径）
    content_data: dict[str, Any]    # 文档的内容数据字典（包含文本、元数据等）

    def source_path(self, parser_engine: str) -> Path:
        """解析源文件的磁盘路径

        【作用】
        根据解析引擎类型，找到文档源文件在磁盘上的实际位置。
        不同的解析引擎可能有不同的文件查找逻辑。

        参数:
            parser_engine: 解析引擎名称（如 "native"、"mineru"、"docling"）

        返回:
            Path: 源文件的完整磁盘路径
        """
        # 【延迟导入】在方法内部导入，避免循环导入
        # 从管道模块导入两个辅助函数
        from lightrag.pipeline import (
            _call_source_file_resolver,  # 调用源文件解析器（可能用户自定义了路径解析逻辑）
            _read_source_file,           # 从 content_data 中读取源文件信息
        )

        # 调用源文件解析器，返回文件的实际路径字符串，然后转为 Path 对象
        return Path(
            _call_source_file_resolver(
                self.rag,                                    # LightRAG 实例（包含配置）
                self.file_path,                              # 原始文件路径
                source_file=_read_source_file(self.content_data),  # 从内容数据中提取源文件信息
                parser_engine=parser_engine,                 # 当前使用的解析引擎
            )
        )

    def resolve(self, parser_engine: str) -> ResolvedSource:
        """解析完整的源文件信息（路径 + 名称 + 输出目录）

        【作用】
        这是解析前的"准备工作"，一次性解析出解析文档所需的三个关键信息：
        1. source_path: 源文件在哪里
        2. document_name: 文档的规范名称
        3. parsed_dir: 解析结果应该存到哪个目录

        【为什么需要规范化文档名？】
        用户可能传入各种形式的路径：
        - 绝对路径: /home/user/docs/report.docx
        - 带提示的路径: hint::report.docx
        - 简单文件名: report.docx
        规范化后统一为 "report.docx"，确保一致性。

        参数:
            parser_engine: 解析引擎名称

        返回:
            ResolvedSource: 包含路径、名称、输出目录的数据对象
        """
        # 【延迟导入】避免循环导入
        from lightrag.utils_pipeline import (
            normalize_document_file_path,  # 规范化文档路径（提取纯文件名）
            parsed_artifact_dir_for,       # 计算解析产物的输出目录
        )

        # 第一步：解析源文件的磁盘路径
        source_path = self.source_path(parser_engine)
        # 第二步：规范化文档名称（去掉路径前缀，只保留文件名）
        document_name = normalize_document_file_path(self.file_path)
        # 第三步：如果规范化失败（返回 "unknown_source"），使用备选名称
        if document_name == "unknown_source":
            # 优先使用源文件的文件名，否则用 doc_id 生成一个
            document_name = source_path.name or f"{self.doc_id}.bin"
        # 第四步：计算解析产物的输出目录
        # 通常是 __parsed__/<文档名>.parsed/ 这样的结构
        parsed_dir = parsed_artifact_dir_for(
            document_name, parent_hint=source_path.parent
        )
        # 返回打包好的三个信息
        return ResolvedSource(source_path, document_name, parsed_dir)

    async def archive_source(self, source_path: str) -> str | None:
        """归档源文件（解析成功后的清理操作）

        【作用】
        文档解析成功并且内容已同步到 full_docs 存储后，
        可以将原始源文件移动到归档目录（节省磁盘空间）。

        【什么是 async/await？】
        async def 定义一个异步函数（协程），await 等待异步操作完成。
        文件操作（移动、复制）可能耗时，用异步可以避免阻塞其他任务。

        【为什么通过 pipeline 模块调用？】
        通过 lightrag.pipeline 的命名空间间接调用，
        这样已有的测试（通过 patch 拦截 pipeline 模块中的函数）仍然有效。

        参数:
            source_path: 要归档的源文件路径

        返回:
            str | None: 归档后的文件路径，如果不需要归档则返回 None
        """
        # 导入 pipeline 模块（作为整体模块导入，而非导入具体函数）
        # 这样测试中 patch("lightrag.pipeline.archive_docx_source_after_full_docs_sync") 才能生效
        import lightrag.pipeline as _pipeline

        # 调用归档函数，等待异步操作完成
        return await _pipeline.archive_docx_source_after_full_docs_sync(source_path)


@dataclass
class ParseResult:
    """解析结果 —— 解析器完成工作后的结构化输出

    【作用】
    当一个文档被成功解析后，所有有用的信息都打包在这个对象中：
    - 文档 ID 和路径（标识是哪个文档）
    - 解析格式（用什么方式解析的）
    - 解析出的文本内容（最重要的输出）
    - 可选的附加信息（块文件路径、引擎名称、警告等）

    【to_dict() 的设计】
    to_dict() 方法只输出有实际值的字段，不会输出值为 None 或 False 的字段。
    这确保了与旧版代码的兼容性（旧代码用 .get() 读取字段）。
    """

    doc_id: str                              # 文档唯一标识符
    file_path: str                           # 文档文件路径
    parse_format: str                        # 解析格式（如 "text"、"markdown"）
    content: str                             # 解析出的文本内容（核心输出）
    blocks_path: str = ""                    # 内容块文件路径（可选，默认空字符串）
    parse_engine: str | None = None          # 使用的解析引擎名称（可选）
    parse_stage_skipped: bool = False        # 是否跳过了解析阶段（复用已有结果时为 True）
    parse_warnings: dict[str, Any] | None = None  # 解析过程中的警告信息（可选）

    def to_dict(self) -> dict[str, Any]:
        """将解析结果转换为字典格式

        【设计原则】
        只输出有实际意义的字段：
        - 必填字段（doc_id、file_path 等）总是输出
        - 可选字段只在有值时才输出（避免多余的 None/False 键）
        这样下游代码用 result.get("parse_engine") 时，
        没有该键就返回 None，行为与旧版完全一致。

        返回:
            dict: 包含解析结果的字典
        """
        # 必填字段总是包含在输出中
        out: dict[str, Any] = {
            "doc_id": self.doc_id,
            "file_path": self.file_path,
            "parse_format": self.parse_format,
            "content": self.content,
            "blocks_path": self.blocks_path,
        }
        # 可选字段：只在有实际值时才添加到字典中
        if self.parse_engine is not None:      # 有引擎名称时才输出
            out["parse_engine"] = self.parse_engine
        if self.parse_stage_skipped:           # 跳过了解析阶段时才输出
            out["parse_stage_skipped"] = True
        if self.parse_warnings:                # 有警告信息时才输出
            out["parse_warnings"] = self.parse_warnings
        return out


# ==================== 抽象基类 ====================
# 【什么是抽象基类（ABC）？】
# 抽象基类就像一个"合同模板"：
# - 它定义了子类必须实现的方法（用 @abstractmethod 标记）
# - 你不能直接创建抽象基类的实例（就像不能签一个空白合同）
# - 子类必须实现所有抽象方法，否则也无法创建实例
# 这确保了所有解析器都有统一的接口，管道可以一视同仁地调用它们


class BaseParser(ABC):
    """所有解析引擎的抽象基类（模板/蓝图）

    【作用】
    定义了每个解析器必须实现的接口：
    1. 设置 engine_name 属性（标识自己是哪个引擎）
    2. 实现 parse() 方法（执行实际的文档解析）

    【子类示例】
    - NativeDocxParser: 解析 .docx 文件（engine_name = "native"）
    - MinerUParser: 调用 MinerU 服务解析（engine_name = "mineru"）
    - DoclingParser: 调用 Docling 服务解析（engine_name = "docling"）

    【能力元数据在哪里？】
    支持的文件后缀、队列组、端点需求等信息不在这里定义，
    而是在注册表的 ParserSpec 中声明。这样查询"哪些引擎支持 .pdf"
    时不需要导入具体的解析器代码。
    """

    engine_name: str  # 引擎名称标识（子类必须设置，如 "native"、"mineru"）

    # 【@abstractmethod 装饰器】
    # 标记这个方法为"抽象方法"，子类必须实现它
    # 如果子类没有实现 parse()，Python 会在创建实例时报错
    @abstractmethod
    async def parse(self, ctx: ParseContext) -> ParseResult:
        """解析一个文档并返回解析结果

        【这是每个解析器必须实现的核心方法】

        参数:
            ctx: ParseContext 对象，包含解析所需的所有信息
                 （LightRAG 实例、文档 ID、文件路径、内容数据）

        返回:
            ParseResult: 解析结果对象，包含提取出的文本内容和元数据

        【async 的含义】
        这是一个异步方法，因为解析可能涉及：
        - 网络请求（外部解析服务）
        - 文件 I/O（读取大文件）
        使用 async 可以在等待时处理其他文档，提高效率。
        """
        ...  # 省略号表示这是抽象方法，没有具体实现（由子类提供）
