"""解析器引擎注册表 —— 所有解析器的"电话簿"

【文件作用】
这个文件就像一个"电话簿"或"目录"，记录了所有可用的解析器引擎的信息。
它只存储"元数据"（名称、支持的文件类型、实现类的位置），
而不会真正导入解析器的代码。

【为什么需要注册表？】
想象你有 10 个解析器，每个都依赖不同的库（httpx、python-docx 等）。
如果每次查询"哪些引擎支持 .pdf"都要导入所有解析器，会非常慢。
注册表让你不用导入具体实现就能查询能力信息。

【核心概念】
- ParserSpec: 解析器规格说明（名称、支持的后缀、实现类位置）
- _REGISTRY: 全局注册表字典（引擎名 → ParserSpec）
- get_parser(): 延迟导入并缓存解析器实例
- register_parser(): 注册新的解析器引擎（支持第三方插件）

【设计模式：延迟加载】
只有当真正需要解析文档时，才会导入具体的解析器实现。
这样启动服务器时不需要安装所有解析器的依赖。
"""

# ==================== 导入依赖 ====================
from __future__ import annotations  # 支持新式类型注解语法

import importlib    # 动态导入模块（根据字符串名称导入 Python 模块）
import os           # 操作系统接口（读取环境变量）
from dataclasses import dataclass, field  # 数据类和字段默认值
from typing import TYPE_CHECKING, Callable  # 类型提示

# 解析引擎名称常量（字符串标识符）
from lightrag.constants import (
    PARSER_ENGINE_DOCLING,   # "docling" - Docling 外部解析服务
    PARSER_ENGINE_LEGACY,    # "legacy" - 旧版解析器
    PARSER_ENGINE_MINERU,    # "mineru" - MinerU 外部解析服务
    PARSER_ENGINE_NATIVE,    # "native" - 原生解析器（纯 Python）
)

# 只在类型检查时导入 BaseParser，避免循环导入
if TYPE_CHECKING:
    from lightrag.parser.base import BaseParser

# ==================== 内部格式处理器 ====================
# 这两个引擎不是用户可选的，它们是内部使用的：
# - reuse: 复用已有的解析结果（文档重新处理时不需要重新解析）
# - passthrough: 直接透传内容（已经是纯文本，不需要解析）
PARSER_ENGINE_REUSE = "reuse"
PARSER_ENGINE_PASSTHROUGH = "passthrough"

# MinerU API 的有效模式（官方云服务 或 本地部署）
_VALID_MINERU_API_MODES = {"official", "local"}


# ==================== 端点能力检测函数 ====================
# 【什么是端点（Endpoint）？】
# 端点就是外部服务的网络地址（URL）。
# 外部解析器（MinerU、Docling）需要配置服务端点才能工作。
# 这些函数检查环境变量中是否配置了相应的端点。


def _mineru_endpoint_configured() -> bool:
    """检查 MinerU 解析服务的端点是否已配置

    【逻辑】
    - 官方模式(official): 需要配置 API Token
    - 本地模式(local): 需要配置本地服务端点 URL

    返回:
        bool: True 表示端点已配置，可以使用 MinerU 解析器
    """
    # 读取 MinerU API 模式（默认 "local"）
    mode = os.getenv("MINERU_API_MODE", "local").strip().lower()
    if mode == "official":
        # 官方模式：检查是否配置了 API Token
        return bool(os.getenv("MINERU_API_TOKEN", "").strip())
    if mode == "local":
        # 本地模式：检查是否配置了本地服务端点
        return bool(os.getenv("MINERU_LOCAL_ENDPOINT", "").strip())
    return False  # 未知模式，视为未配置


def _mineru_endpoint_requirement() -> str | None:
    """返回 MinerU 端点未配置时缺少的环境变量名称

    【作用】
    当 MinerU 端点未配置时，告诉用户需要设置哪个环境变量。
    用于生成友好的错误提示信息。

    返回:
        str | None: 缺少的环境变量名，如果模式无效则返回提示信息
    """
    mode = os.getenv("MINERU_API_MODE", "local").strip().lower()
    if mode == "official":
        return "MINERU_API_TOKEN"       # 官方模式需要 Token
    if mode == "local":
        return "MINERU_LOCAL_ENDPOINT"  # 本地模式需要端点 URL
    # 模式无效，提示用户设置正确的模式
    allowed = ", ".join(sorted(_VALID_MINERU_API_MODES))
    return f"valid MINERU_API_MODE ({allowed})"


def _env_endpoint_configured(env_name: str) -> Callable[[], bool]:
    """创建一个检查指定环境变量是否已配置的函数

    【什么是闭包（Closure）？】
    这个函数返回另一个函数（lambda），返回的函数"记住"了 env_name 的值。
    这样每个解析器可以有自己的端点检查函数，而不需要写很多重复代码。

    参数:
        env_name: 要检查的环境变量名称（如 "DOCLING_ENDPOINT"）

    返回:
        Callable: 一个无参数函数，调用时返回该环境变量是否已配置
    """
    # lambda 创建一个匿名函数，检查环境变量是否有非空值
    return lambda: bool(os.getenv(env_name, "").strip())


# ==================== 解析器规格说明 ====================
# 【frozen=True 的含义】
# frozen=True 让这个数据类变成"不可变的"（创建后不能修改字段值）。
# 这确保了注册表中的规格说明不会被意外修改。


@dataclass(frozen=True)
class ParserSpec:
    """解析器规格说明 —— 描述一个解析引擎的"能力卡片"

    【作用】
    存储管道路由和门控所需的所有信息，而不需要导入解析器实现。
    就像一本书的目录页，告诉你内容在第几页，而不需要翻开每一页。

    【字段说明】
    - engine_name: 引擎名称（如 "native"、"mineru"）
    - impl: 实现类的位置（"module:Class" 格式，延迟导入）
    - suffixes: 支持的文件后缀集合（如 {"pdf", "docx"}）
    - user_selectable: 用户是否可以选择这个引擎
    - queue_group: 队列组（同组引擎共享并发限制）
    - concurrency: 并发数（None 表示由 LightRAG 实例配置决定）
    - endpoint_configured: 检查端点是否可用的函数
    - endpoint_requirement: 返回缺少的环境变量名的函数
    """

    engine_name: str          # 引擎名称标识（如 "native"、"mineru"、"docling"）
    impl: str                 # 实现类位置（如 "lightrag.parser.native_dispatch:NativeParser"）
    suffixes: frozenset[str]  # 支持的文件后缀（不可变集合，如 {"pdf", "docx"}）
    user_selectable: bool = True   # 用户是否可选（内部引擎 reuse/passthrough 为 False）
    queue_group: str = PARSER_ENGINE_NATIVE  # 队列组（同组共享并发数）
    # 并发数：注册时可以硬编码（如第三方插件），
    # None 表示由 LightRAG 实例的 max_parallel_parse_* 字段决定
    concurrency: int | None = None
    # 端点检查函数：返回 True 表示外部服务可用
    endpoint_configured: Callable[[], bool] = field(default=lambda: True)
    # 端点需求函数：返回缺少的环境变量名（用于错误提示）
    endpoint_requirement: Callable[[], str | None] = field(default=lambda: None)


# ==================== 文件后缀能力表 ====================
# 【frozenset 是什么？】
# frozenset 是"不可变的集合"，创建后不能添加或删除元素。
# 用在这里是因为支持的文件类型是固定的，不应该被修改。

# 旧版解析器支持的文件后缀（非常广泛，包括文本、代码、办公文档等）
_LEGACY_SUFFIXES = frozenset(
    {
        # 文本和标记语言
        "txt", "md", "mdx",
        # 办公文档
        "pdf", "docx", "pptx", "xlsx", "rtf", "odt",
        # 网页和结构化数据
        "tex", "epub", "html", "htm", "csv", "json", "xml", "yaml", "yml",
        # 配置和日志
        "log", "conf", "ini", "properties", "sql",
        # 脚本和批处理
        "bat", "sh",
        # 编程语言源代码
        "c", "h", "cpp", "hpp", "py", "java", "js", "ts",
        "swift", "go", "rb", "php",
        # 样式表
        "css", "scss", "less",
    }
)
# MinerU 解析服务支持的文件后缀（办公文档 + 图片）
_MINERU_SUFFIXES = frozenset(
    {
        # 办公文档（包括旧版格式 .doc/.ppt/.xls）
        "pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx",
        # 图片格式（MinerU 支持 OCR 识别图片中的文字）
        "png", "jpg", "jpeg", "jp2", "webp", "gif", "bmp",
    }
)
# Docling 解析服务支持的文件后缀
_DOCLING_SUFFIXES = frozenset(
    {
        # 办公文档
        "pdf", "docx", "pptx", "xlsx",
        # 标记语言和网页
        "md", "html", "xhtml",
        # 图片格式
        "png", "jpg", "jpeg", "tiff", "webp", "bmp",
    }
)


# ==================== 全局注册表 ====================
# 这是所有解析引擎的"电话簿"：引擎名称 → 规格说明
_REGISTRY: dict[str, ParserSpec] = {
    # --- 原生解析器（纯 Python 实现，无需外部服务） ---
    PARSER_ENGINE_NATIVE: ParserSpec(
        engine_name=PARSER_ENGINE_NATIVE,
        # 实现类位置：native_dispatch 模块中的 NativeParser 类
        # NativeParser 内部根据文件后缀选择 docx 或 markdown 解析器
        impl="lightrag.parser.native_dispatch:NativeParser",
        suffixes=frozenset({"docx", "md", "textpack"}),  # 支持 .docx、.md、.textpack
        queue_group=PARSER_ENGINE_NATIVE,  # 使用原生队列组
        # 内置引擎的并发数由 LightRAG 实例的 max_parallel_parse_* 字段控制
    ),
    # --- 旧版解析器（支持最广泛的文件格式） ---
    PARSER_ENGINE_LEGACY: ParserSpec(
        engine_name=PARSER_ENGINE_LEGACY,
        impl="lightrag.parser.legacy.parser:LegacyParser",
        suffixes=_LEGACY_SUFFIXES,  # 支持 40+ 种文件格式
        queue_group=PARSER_ENGINE_NATIVE,  # 共享原生队列池（本地解析，无网络请求）
    ),
    # --- MinerU 外部解析服务 ---
    PARSER_ENGINE_MINERU: ParserSpec(
        engine_name=PARSER_ENGINE_MINERU,
        impl="lightrag.parser.external.mineru.parser:MinerUParser",
        suffixes=_MINERU_SUFFIXES,  # 支持办公文档和图片
        queue_group=PARSER_ENGINE_MINERU,  # 独立队列组（由 max_parallel_parse_mineru 控制）
        endpoint_configured=_mineru_endpoint_configured,    # 检查端点是否配置
        endpoint_requirement=_mineru_endpoint_requirement,  # 返回缺少的环境变量
    ),
    # --- Docling 外部解析服务 ---
    PARSER_ENGINE_DOCLING: ParserSpec(
        engine_name=PARSER_ENGINE_DOCLING,
        impl="lightrag.parser.external.docling.parser:DoclingParser",
        suffixes=_DOCLING_SUFFIXES,  # 支持办公文档、网页和图片
        queue_group=PARSER_ENGINE_DOCLING,  # 独立队列组（由 max_parallel_parse_docling 控制）
        endpoint_configured=_env_endpoint_configured("DOCLING_ENDPOINT"),  # 检查 DOCLING_ENDPOINT
        endpoint_requirement=lambda: "DOCLING_ENDPOINT",  # 缺少时提示设置此变量
    ),
    # --- 内部格式处理器（用户不可选） ---
    # reuse: 复用已有的解析结果（文档重新处理时跳过解析步骤）
    PARSER_ENGINE_REUSE: ParserSpec(
        engine_name=PARSER_ENGINE_REUSE,
        impl="lightrag.parser.noop:ReuseParser",
        suffixes=frozenset(),       # 空集合（不通过后缀匹配）
        user_selectable=False,      # 用户不可选择
    ),
    # passthrough: 直接透传（内容已是纯文本，无需解析）
    PARSER_ENGINE_PASSTHROUGH: ParserSpec(
        engine_name=PARSER_ENGINE_PASSTHROUGH,
        impl="lightrag.parser.noop:PassthroughParser",
        suffixes=frozenset(),       # 空集合
        user_selectable=False,      # 用户不可选择
    ),
}

# 解析器实例缓存：(engine_name, impl) → 实例对象
# 用 impl 作为键的一部分，确保重新注册不同实现时不会返回旧缓存
_INSTANCE_CACHE: dict[tuple[str, str], "BaseParser"] = {}


# ==================== 注册表操作函数 ====================


def register_parser(spec: ParserSpec) -> None:
    """注册（或覆盖）一个解析器引擎的规格说明

    【作用】
    允许第三方插件注册自己的解析器引擎。
    如果引擎名已存在，新的规格会覆盖旧的。

    参数:
        spec: ParserSpec 对象，包含引擎的所有元数据
    """
    _REGISTRY[spec.engine_name] = spec  # 直接写入全局注册表


def parser_specs_snapshot() -> dict[str, ParserSpec]:
    """返回注册表的浅拷贝快照

    【为什么需要快照？】
    管道在批次开始时拍一个快照，整个批次期间使用这个快照。
    这样即使有并发的 register_parser 调用，也不会影响正在处理的批次。
    就像拍照一样——拍下那一刻的状态，之后怎么变都不影响照片。

    返回:
        dict: 注册表的浅拷贝（新的字典对象，但值是同一个 ParserSpec 引用）
    """
    return dict(_REGISTRY)  # dict() 创建浅拷贝


def _table(specs: dict[str, ParserSpec] | None) -> dict[str, ParserSpec]:
    """内部辅助：如果传入了快照就用快照，否则用全局注册表"""
    return specs if specs is not None else _REGISTRY


def get_parser(engine: str, *, specs: dict[str, ParserSpec] | None = None):
    """获取指定引擎的解析器实例（带缓存）

    【延迟加载的核心】
    这是唯一真正导入解析器代码的地方。
    第一次调用时：导入模块 → 获取类 → 创建实例 → 缓存
    后续调用：直接返回缓存的实例

    【importlib 是什么？】
    importlib 是 Python 的动态导入工具。
    普通 import 必须在代码写死模块名，
    importlib 可以根据字符串变量动态导入任意模块。

    参数:
        engine: 引擎名称（如 "native"、"mineru"）
        specs: 可选的注册表快照（默认用全局注册表）

    返回:
        BaseParser | None: 解析器实例，引擎不存在时返回 None
    """
    # 从注册表中查找引擎规格
    spec = _table(specs).get(engine)
    if spec is None:
        return None  # 引擎未注册

    # 检查缓存：(engine_name, impl) 作为缓存键
    cache_key = (engine, spec.impl)
    inst = _INSTANCE_CACHE.get(cache_key)
    if inst is None:
        # 缓存未命中：需要导入并创建实例
        # spec.impl 格式为 "module.path:ClassName"
        # partition(":") 分割为 ("module.path", ":", "ClassName")
        module_path, _, cls_name = spec.impl.partition(":")
        # 动态导入模块，然后获取其中的类
        cls = getattr(importlib.import_module(module_path), cls_name)
        # 创建类的实例（所有解析器都是无参构造）
        inst = cls()
        # 存入缓存，下次直接返回
        _INSTANCE_CACHE[cache_key] = inst
    return inst


def supported_parser_engines(
    specs: dict[str, ParserSpec] | None = None,
) -> frozenset[str]:
    """获取用户可选的解析引擎名称集合

    【作用】
    返回所有 user_selectable=True 的引擎名称。
    用于 API 接口验证用户传入的引擎名是否合法。
    内部引擎（reuse、passthrough）不会出现在结果中。

    返回:
        frozenset[str]: 如 {"native", "legacy", "mineru", "docling"}
    """
    return frozenset(
        name for name, spec in _table(specs).items() if spec.user_selectable
    )


def available_engine_suffixes(
    specs: dict[str, ParserSpec] | None = None,
) -> frozenset[str]:
    """获取当前可用的所有文件后缀（并集）

    【作用】
    返回所有"当前可用"引擎支持的文件后缀的并集。
    "当前可用"意味着：
    1. 用户可选（user_selectable=True）
    2. 端点已配置（endpoint_configured() 返回 True）

    【使用场景】
    - API 上传接口：验证上传文件的后缀是否支持
    - 文档扫描：确定哪些文件可以被处理

    【动态性】
    默认部署（无外部服务）：只返回 native + legacy 的后缀
    配置了 MINERU_LOCAL_ENDPOINT 后：自动加入 mineru 的后缀
    注册了第三方引擎后：自动加入该引擎的后缀

    返回:
        frozenset[str]: 所有可用后缀的不可变集合
    """
    out: set[str] = set()  # 用普通 set 收集结果（最后转为 frozenset）
    for spec in _table(specs).values():
        # 只包含用户可选且端点已配置的引擎
        if spec.user_selectable and spec.endpoint_configured():
            out |= spec.suffixes  # 并集操作（|= 等同于 out = out | spec.suffixes）
    return frozenset(out)  # 转为不可变集合返回


def suffix_capabilities(
    engine: str, specs: dict[str, ParserSpec] | None = None
) -> frozenset[str]:
    """获取指定引擎支持的文件后缀集合

    参数:
        engine: 引擎名称
        specs: 可选的注册表快照

    返回:
        frozenset[str]: 该引擎支持的后缀集合，引擎不存在时返回空集合
    """
    spec = _table(specs).get(engine)
    return spec.suffixes if spec is not None else frozenset()


def engine_endpoint_configured(
    engine: str, specs: dict[str, ParserSpec] | None = None
) -> bool:
    """检查指定引擎的外部端点是否已配置

    参数:
        engine: 引擎名称
        specs: 可选的注册表快照

    返回:
        bool: True 表示端点已配置（或引擎不需要端点）
    """
    spec = _table(specs).get(engine)
    return spec.endpoint_configured() if spec is not None else True


def engine_endpoint_requirement(
    engine: str, specs: dict[str, ParserSpec] | None = None
) -> str | None:
    """获取指定引擎缺少的环境变量名称

    参数:
        engine: 引擎名称
        specs: 可选的注册表快照

    返回:
        str | None: 缺少的环境变量名，如果已配置则返回 None
    """
    spec = _table(specs).get(engine)
    return spec.endpoint_requirement() if spec is not None else None
