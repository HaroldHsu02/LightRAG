"""原生引擎入口——按源文件后缀分发。

【文件作用】
这是"原生解析引擎"（native engine）的统一入口。
注册表只暴露一个名为 ``native`` 的引擎，对应一个实现；
路由阶段得到引擎名后，``get_parser("native")`` 返回的就是这一个实例。
后缀能力（``docx`` / ``md`` / ``textpack``）在注册表规格上声明，
但它们并不负责挑选具体实现——那是这个分发器（dispatcher）的工作。

【什么是分发器（dispatcher）？】
分发器就像一个"总机接线员"：它本身不干活，
而是根据来电者（文件后缀）把请求转接给对应的部门（具体解析器）。

它把**整个** ``parse(ctx)`` 委托给匹配的具体解析器
（而不是继承 :class:`NativeParserBase` 只转发
``extract`` / ``build_ir`` 钩子），这样每个具体解析器都能保留自己的
``sidecar_path_style``——docx 保持 ``basename_only``（字节级等价的标准输出），
而 markdown 使用 ``with_prefix``。
"""

# 支持新式类型注解语法
from __future__ import annotations

# Path：用于处理文件路径，方便提取文件后缀名
from pathlib import Path

# 原生引擎名称常量（值为 "native"）
from lightrag.constants import PARSER_ENGINE_NATIVE
# 解析器基类，以及解析上下文/解析结果类型
from lightrag.parser.base import BaseParser, ParseContext, ParseResult

# 属于 markdown 家族的文件后缀集合（.md 和 .textpack）
_MARKDOWN_SUFFIXES = {".md", ".textpack"}


class NativeParser(BaseParser):
    """按文件后缀把文档路由到 docx 或 markdown 原生解析器。

    【作用】
    这是原生引擎的"门面"。它根据文件后缀判断该用哪个
    具体解析器：markdown 类后缀走 markdown 解析器，
    其余默认走 docx 解析器。
    """

    engine_name = PARSER_ENGINE_NATIVE  # 引擎名，固定为 "native"

    def __init__(self) -> None:
        """初始化：两个具体解析器先都置为空（延迟创建）。

        【什么是延迟创建（lazy）？】
        不在一开始就创建对象，而是等真正需要时才创建，
        可以节省启动时间和内存。
        """
        self._docx: BaseParser | None = None  # docx 解析器缓存，初始为空
        self._markdown: BaseParser | None = None  # markdown 解析器缓存，初始为空

    def _docx_parser(self) -> BaseParser:
        """获取（必要时创建）docx 解析器实例。

        返回:
            BaseParser: docx 原生解析器实例
        """
        parser = self._docx  # 先看缓存里有没有
        if parser is None:  # 缓存为空说明还没创建过
            # 延迟导入：用到时才导入，避免启动时加载整个 docx 模块
            from lightrag.parser.docx.parser import NativeDocxParser

            parser = NativeDocxParser()  # 创建 docx 解析器实例
            self._docx = parser  # 存入缓存，下次直接复用
        return parser  # 返回解析器实例

    def _markdown_parser(self) -> BaseParser:
        """获取（必要时创建）markdown 解析器实例。

        返回:
            BaseParser: markdown 原生解析器实例
        """
        parser = self._markdown  # 先看缓存里有没有
        if parser is None:  # 缓存为空说明还没创建过
            # 延迟导入：用到时才导入 markdown 解析器模块
            from lightrag.parser.markdown.parser import NativeMarkdownParser

            parser = NativeMarkdownParser()  # 创建 markdown 解析器实例
            self._markdown = parser  # 存入缓存，下次直接复用
        return parser  # 返回解析器实例

    async def parse(self, ctx: ParseContext) -> ParseResult:
        """解析入口：按后缀分发到对应的具体解析器。

        【异步说明】
        这是一个 async 异步函数，内部用 await 等待具体解析器完成。

        参数:
            ctx: 解析上下文（包含文件路径、内容等信息）

        返回:
            ParseResult: 具体解析器产出的解析结果
        """
        # 取出文件后缀并转小写（如 ".DOCX" -> ".docx"）
        suffix = Path(ctx.file_path).suffix.lower()
        if suffix in _MARKDOWN_SUFFIXES:  # 是 markdown 类后缀
            # 委托给 markdown 解析器处理
            return await self._markdown_parser().parse(ctx)
        # 默认走 docx；如果 native 引擎被（错误地）路由到其他后缀，
        # docx 解析器的 validate_source 会抛出一个清晰的错误提示。
        return await self._docx_parser().parse(ctx)
