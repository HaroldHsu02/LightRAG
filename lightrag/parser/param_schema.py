"""参数模式 + 括号感知的扫描器，用于提示参数

【文件作用】
本模块是"参数"的唯一权威来源，这些参数可以附加到
解析器提示或 LIGHTRAG_PARSER 规则中的分块策略选择器上，
例如 ``[-R(chunk_ts=800,chunk_ol=80)]`` 或 ``pdf:legacy-R(chunk_ts=800)``。

【什么是参数模式（schema）？】
模式就是"参数的规格说明"：每个参数叫什么名字、是什么类型、
能用在哪种分块策略上。就像表格的列定义规定了每列填什么。

设计（见 docs/FileProcessingPipeline.md）：

* 在 ``(...)`` 内部，逗号只是参数分隔符；单个参数值
  永远不含 ``,`` ``(`` ``)`` 或 ``]``。
* 参数名使用可读的 ``canonical``（规范）形式，可选带短
  ``alias``（别名）形式；使用前一切规范化为规范名，
  所以内部结构永远不携带别名。
* 参数按"目标"（分块选择器字符 F/R/V/P）声明，带类型
  和它们适用的选择器集合。

分块参数范围：整数 chunk_token_size（别名 chunk_ts）和
chunk_overlap_token_size（别名 chunk_ol），加上布尔值
drop_references（别名 drop_rf，仅段落语义），都通过现有的
每文档 chunk_options 通道流动。Float/enum 分块参数仍会被
友好报错拒绝；添加它们只需注册新的 ParamSpec 条目并在
parse_chunk_params 中加一个额外的 kind 分支。

本模块导入成本低，不依赖 lightrag.parser.routing，所以可以
复用而不会产生导入循环。
"""

# 支持新式类型注解语法（如 str | None）
from __future__ import annotations

import os    # 操作系统接口（读环境变量）
import re    # 正则表达式（验证页码范围）
from collections.abc import Mapping  # 映射类型（只读字典接口）
from dataclasses import dataclass, field  # 数据类和字段默认值
from typing import Any  # 类型提示（Any 表示任意类型）

# 从常量模块导入引擎名和分块选项常量
from lightrag.constants import (
    PARSER_ENGINE_DOCLING,          # "docling" 引擎名
    PARSER_ENGINE_MINERU,           # "mineru" 引擎名
    PROCESS_OPTION_CHUNK_FIXED,     # F：固定分块
    PROCESS_OPTION_CHUNK_PARAGRAH,  # P：段落语义分块
    PROCESS_OPTION_CHUNK_RECURSIVE, # R：递归分块
    PROCESS_OPTION_CHUNK_VECTOR,    # V：向量语义分块
)

# 参数值永远不能包含的字符。``]`` 本来就不会出现
# （_PARSER_HINT_RE 在 ``]`` 处终止括号），但显式拒绝它
# 是为了让错误提示友好，而不是静默截断。
_VALUE_FORBIDDEN = frozenset(",()]")


# ---------------------------------------------------------------------------
# Parenthesis-aware scanners (shared by routing's rule/engine/options splits)
# ---------------------------------------------------------------------------


def split_top_level(text: str, separators: str) -> list[str]:
    """在括号深度 0 处按 separators 中的任意字符切分 text

    【作用】
    智能切分字符串：只在括号外面的分隔符处切分，
    括号内部的分隔符被保护。例如切分 "a,R(x=1,2),b" 用逗号，
    会得到 ["a", "R(x=1,2)", "b"]，括号内的逗号不会拆分。

    总是返回至少一个元素（没有分隔符时是整个字符串）。

    参数:
        text: 要切分的字符串
        separators: 分隔符字符集（如 ";,"）

    返回:
        list: 切分后的字符串列表
    """
    parts: list[str] = []  # 收集切分结果
    depth = 0   # 当前括号深度（0 表示在括号外）
    start = 0   # 当前片段的起始位置
    # 逐字符扫描
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1  # 进入括号，深度加 1
        elif ch == ")":
            if depth > 0:
                depth -= 1  # 离开括号，深度减 1
        elif depth == 0 and ch in separators:
            # 在括号外遇到分隔符 → 切出一个片段
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])  # 加上最后一个片段
    return parts


def take_paren_block(text: str, i: int) -> tuple[str | None, int]:
    """读取从 text[i] 开始的平衡 ``(...)`` 块

    【作用】
    从位置 i 开始提取一个完整的括号块内容。
    例如 text="abc(x=1)y", i=3 → 返回 ("x=1", 8)。

    当 text[i] 打开一个平衡块时返回 ``(inner, 右括号后的索引)``，
    否则返回 ``(None, i)``——用于"这里没有块"（text[i] != '('）
    和"未终止的块"两种情况。需要标记未终止块的调用方
    相应地比较返回的索引 / None。

    参数:
        text: 源字符串
        i: 起始位置（应该是 '(' 的位置）

    返回:
        元组：(括号内文本或 None, 下一个扫描位置)
    """
    # 位置越界或不是 '(' → 没有块
    if i >= len(text) or text[i] != "(":
        return None, i
    depth = 0  # 括号深度
    # 从 i 开始扫描找匹配的右括号
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1  # 遇到左括号，深度加 1
        elif text[j] == ")":
            depth -= 1  # 遇到右括号，深度减 1
            if depth == 0:
                # 找到匹配的右括号，返回内部文本和后续位置
                return text[i + 1 : j], j + 1
    return None, i  # 未终止（没有匹配的右括号）


# ---------------------------------------------------------------------------
# Parameter schema registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """为一组分块选择器声明一个可调提示参数

    【作用】
    描述一个参数的完整规格：名字、别名、类型、适用哪些策略。
    就像产品说明书，规定了参数的所有约束。

    ``kind`` 目前是 ``"int"`` 或 ``"bool"``；这个字段存在是为了
    未来的类型（float/enum/range_list）能无需结构改动就插槽进来。
    ``targets`` 是参数有效的分块选择器字符集合（如 overlap 对 V
    无效，drop_references 只适用于 P）。

    【frozen=True】创建后不可修改，保证参数规格不被篡改。
    """

    canonical: str               # 规范参数名（如 "chunk_token_size"）
    aliases: frozenset[str]      # 别名集合（如 {"chunk_ts"}）
    kind: str                    # 参数类型（"int" 或 "bool"）
    targets: frozenset[str]      # 适用的分块选择器集合
    is_list: bool = False        # 是否可重复（列表型参数）
    min_value: int | None = None # 最小值约束（仅 int）
    names: frozenset[str] = field(init=False)  # 所有名字（规范名+别名，自动生成）

    def __post_init__(self) -> None:
        """初始化后自动计算 names 字段

        【__post_init__ 是什么？】
        这是 dataclass 的特殊方法，在自动生成的 __init__ 之后调用，
        用于做额外的初始化工作。因为 frozen=True 不能直接赋值，
        所以用 object.__setattr__ 绕过冻结限制。
        """
        # names = 规范名 + 所有别名，用于快速查找
        object.__setattr__(self, "names", frozenset({self.canonical}) | self.aliases)


# 所有分块选择器的集合（F/R/V/P）
_ALL_CHUNK_SELECTORS = frozenset(
    {
        PROCESS_OPTION_CHUNK_FIXED,      # F
        PROCESS_OPTION_CHUNK_RECURSIVE,  # R
        PROCESS_OPTION_CHUNK_VECTOR,     # V
        PROCESS_OPTION_CHUNK_PARAGRAH,   # P
    }
)

# 第一阶段注册表——保持这个列表精简；扩展它（且只扩展它）
# 就能增加提示参数覆盖。
_CHUNK_PARAM_SPECS: tuple[ParamSpec, ...] = (
    # 分块大小参数（所有策略都可用）
    ParamSpec(
        canonical="chunk_token_size",       # 规范名
        aliases=frozenset({"chunk_ts"}),    # 别名 chunk_ts
        kind="int",                         # 整数类型
        targets=_ALL_CHUNK_SELECTORS,       # 适用所有策略
        min_value=1,                        # 最小为 1
    ),
    # 分块重叠大小参数
    ParamSpec(
        canonical="chunk_overlap_token_size",
        aliases=frozenset({"chunk_ol"}),
        kind="int",
        # 语义向量（V）分块没有重叠概念，所以不包含 V。
        targets=frozenset(
            {
                PROCESS_OPTION_CHUNK_FIXED,
                PROCESS_OPTION_CHUNK_RECURSIVE,
                PROCESS_OPTION_CHUNK_PARAGRAH,
            }
        ),
        min_value=0,  # 可以为 0（无重叠）
    ),
    # 仅段落语义：分块前丢弃末尾的参考文献部分。
    # 检测调优旋钮（尾部窗口/标题前缀）仅环境变量，
    # 由分块器实时读取，所以只有这个开关是提示参数。
    ParamSpec(
        canonical="drop_references",
        aliases=frozenset({"drop_rf"}),
        kind="bool",  # 布尔类型
        targets=frozenset({PROCESS_OPTION_CHUNK_PARAGRAH}),  # 仅 P
    ),
)

# 构建 名字→规格 的查找字典（包括规范名和别名）
_CHUNK_PARAM_BY_NAME: dict[str, ParamSpec] = {}
for _spec in _CHUNK_PARAM_SPECS:
    for _name in _spec.names:
        _CHUNK_PARAM_BY_NAME[_name] = _spec


def supported_chunk_param_names() -> str:
    """逗号连接的规范名，用于友好的错误消息

    返回:
        str: 如 "chunk_overlap_token_size, chunk_token_size, drop_references"
    """
    return ", ".join(sorted(spec.canonical for spec in _CHUNK_PARAM_SPECS))


def _parse_int(value: str) -> int | None:
    """尝试把字符串解析为十进制整数，失败返回 None

    参数:
        value: 要解析的字符串

    返回:
        int | None: 解析出的整数，或 None（无效）
    """
    try:
        return int(value, 10)  # 按十进制解析
    except (TypeError, ValueError):
        return None  # 类型错误或值错误都返回 None


def parse_chunk_params(
    text: str, *, selector: str, label: str
) -> tuple[dict[str, Any], list[str]]:
    """把一个分块策略参数块解析为规范字典

    【作用】
    把像 "chunk_ts=800,chunk_ol=80" 这样的参数字符串
    解析成字典 {"chunk_token_size": 800, "chunk_overlap_token_size": 80}。
    别名会被规范化为规范名。

    text 是 ``(...)`` 内部的原始文本（只有参数分隔符——
    没有外围括号）。selector 是块附加的分块字符
    （F/R/V/P）。返回 ``(canonical_dict, errors)``；errors 为空
    当且仅当块完全有效。别名在返回字典中被规范化为规范名。

    布尔参数可以裸写为标志——P(drop_rf) 是 P(drop_rf=true) 的
    简写。非布尔参数仍需要显式的 key=value 形式。

    参数:
        text: 参数块文本
        selector: 分块选择器字符
        label: 用于错误消息的标签

    返回:
        元组：(规范参数字典, 错误列表)
    """
    result: dict[str, Any] = {}  # 结果字典
    errors: list[str] = []       # 错误列表
    seen: set[str] = set()       # 已出现的参数（检查重复）

    # 按逗号切分各个参数（括号感知）
    for raw in split_top_level(text, ","):
        segment = raw.strip()
        if not segment:
            errors.append(f"{label}: empty parameter")  # 空参数
            continue
        if "=" in segment:
            # key=value 形式
            key, _, value = segment.partition("=")
            key = key.strip()
            value = value.strip()
            flag_form = False
        else:
            # 裸标志形式，如 drop_rf。仅对布尔参数有效，
            # 是 drop_rf=true 的简写。
            key = segment
            value = ""
            flag_form = True

        # 查找参数规格
        spec = _CHUNK_PARAM_BY_NAME.get(key)
        if spec is None:
            # 未知参数
            errors.append(
                f"{label}: unknown parameter {key!r}; supported parameters: "
                f"{supported_chunk_param_names()}"
            )
            continue
        if selector not in spec.targets:
            # 参数不适用于该分块策略
            errors.append(
                f"{label}: parameter {spec.canonical!r} is not supported for "
                f"chunk strategy {selector!r}"
            )
            continue
        if flag_form:
            if spec.kind != "bool":
                # 非布尔参数不能裸写
                errors.append(
                    f"{label}: parameter {spec.canonical!r} must be written as "
                    "'key=value'; only boolean flags may be written bare"
                )
                continue
            value = "true"  # 裸布尔标志表示 True
        if any(ch in _VALUE_FORBIDDEN for ch in value):
            # 值包含禁止字符
            errors.append(
                f"{label}: value for {spec.canonical!r} may not contain any of "
                "',' '(' ')' ']'"
            )
            continue
        if spec.canonical in seen and not spec.is_list:
            # 非列表参数不能重复
            errors.append(f"{label}: parameter {spec.canonical!r} may not be repeated")
            continue
        seen.add(spec.canonical)

        # 根据类型解析值
        if spec.kind == "int":
            parsed = _parse_int(value)
            if parsed is None:
                errors.append(
                    f"{label}: value for {spec.canonical!r} must be an integer, "
                    f"got {value!r}"
                )
                continue
            if spec.min_value is not None and parsed < spec.min_value:
                # 小于最小值
                errors.append(
                    f"{label}: value for {spec.canonical!r} must be >= "
                    f"{spec.min_value}, got {parsed}"
                )
                continue
            result[spec.canonical] = parsed  # 存入规范名
        elif spec.kind == "bool":
            parsed_bool = _parse_bool(value)
            if parsed_bool is None:
                errors.append(
                    f"{label}: value for {spec.canonical!r} must be a boolean "
                    f"(true/false), got {value!r}"
                )
                continue
            result[spec.canonical] = parsed_bool
        else:  # pragma: no cover - 目前只注册了 int/bool 类型
            errors.append(
                f"{label}: parameter {spec.canonical!r} has unsupported type "
                f"{spec.kind!r}"
            )

    # 跨字段不变量：在这里拒绝显式的 overlap >= size 组合，
    # 这样每个调用方（规则启动验证和文件名提示验证）都
    # 统一拒绝它，而不是只在入队时才失败。
    overlap_error = chunk_param_overlap_error(result)
    if overlap_error is not None:
        errors.append(f"{label}: {overlap_error}")

    return result, errors


def chunk_param_overlap_error(params: Mapping[str, Any]) -> str | None:
    """当块设置了无效的 overlap/size 组合时返回错误字符串

    【作用】
    检查一个逻辑约束：重叠大小必须小于分块大小。
    只有当 params 中同时显式存在 chunk_token_size 和
    chunk_overlap_token_size 时才检查这个跨字段不变量
    （解析后的规范字典）。只给一个时，有效值取决于环境变量 /
    addon_params，无法在这里评估——那种情况留给上传时
    对解析快照的 _validate_effective_chunk_overlap。对有效
    或未完全指定的组合返回 None。

    参数:
        params: 解析后的规范参数字典

    返回:
        str | None: 错误消息，或 None（有效）
    """
    size = params.get("chunk_token_size")        # 分块大小
    overlap = params.get("chunk_overlap_token_size")  # 重叠大小
    # 两者都存在且重叠 >= 大小 → 错误
    if size is not None and overlap is not None and overlap >= size:
        return (
            f"chunk_overlap_token_size ({overlap}) must be < chunk_token_size ({size})"
        )
    return None  # 有效


# ---------------------------------------------------------------------------
# Engine parameters (Phase 2) — per-file params attached to the engine token,
# e.g. ``mineru(page_range=1-3,language=en)`` / ``docling(force_ocr=true)``.
# Keyed by engine name (unlike chunk params, which are keyed by F/R/V/P).
# ---------------------------------------------------------------------------

# 布尔真值集合（这些字符串被视为 True）
_BOOL_TRUE = frozenset({"1", "true", "yes", "on", "t", "y"})
# 布尔假值集合（这些字符串被视为 False）
_BOOL_FALSE = frozenset({"0", "false", "no", "off", "f", "n"})
# 单个页码范围片段：``N`` 或 ``N-M``（正数/顺序单独验证）。
_PAGE_SEGMENT_RE = re.compile(r"^\d+(?:-\d+)?$")


@dataclass(frozen=True)
class EngineParamSpec:
    """声明一个可调引擎参数（第二阶段）

    【作用】
    与分块参数 ParamSpec 分开（后者需要 F/R/V/P 选择器的
    targets 集合，这对引擎没有意义）。``kind`` 是
    ``"str"`` / ``"enum"`` / ``"bool"`` 之一。``is_list`` 标记重复键
    参数（page_range），其规范值是逗号连接的字符串。
    ``enum_values`` 约束 ``"enum"`` 参数的可选值。

    参数:
        canonical: 规范参数名
        aliases: 别名集合
        kind: 参数类型
        is_list: 是否可重复
        enum_values: 枚举可选值集合
    """

    canonical: str                          # 规范参数名
    aliases: frozenset[str]                 # 别名集合
    kind: str                               # 类型（str/enum/bool）
    is_list: bool = False                   # 是否可重复
    enum_values: frozenset[str] | None = None  # 枚举可选值
    names: frozenset[str] = field(init=False)  # 所有名字（自动生成）

    def __post_init__(self) -> None:
        """初始化后计算 names（规范名+别名）"""
        object.__setattr__(self, "names", frozenset({self.canonical}) | self.aliases)


# 第二阶段注册表——按引擎名键控；通过添加规格来扩展
# （新引擎则加新的字典条目）。这里没有的引擎不接受任何参数。
_ENGINE_PARAM_SPECS: dict[str, tuple[EngineParamSpec, ...]] = {
    # MinerU 引擎的参数
    PARSER_ENGINE_MINERU: (
        EngineParamSpec(
            canonical="page_range",     # 页码范围
            aliases=frozenset({"pr"}),  # 别名 pr
            kind="str",                 # 字符串类型
            is_list=True,               # 可重复（多段）
        ),
        EngineParamSpec(canonical="language", aliases=frozenset(), kind="str"),
        EngineParamSpec(
            canonical="local_parse_method",  # 本地解析方法
            aliases=frozenset({"local_pm"}),
            kind="enum",                     # 枚举类型
            enum_values=frozenset({"auto", "txt", "ocr"}),  # 可选值
        ),
    ),
    # Docling 引擎的参数
    PARSER_ENGINE_DOCLING: (
        EngineParamSpec(canonical="force_ocr", aliases=frozenset({"ocr"}), kind="bool"),
    ),
}

# 构建 引擎名→(参数名→规格) 的嵌套查找字典
_ENGINE_PARAM_BY_NAME: dict[str, dict[str, EngineParamSpec]] = {
    engine: {name: spec for spec in specs for name in spec.names}
    for engine, specs in _ENGINE_PARAM_SPECS.items()
}


def engine_params_supported(engine: str) -> bool:
    """检查引擎是否声明了任何可调提示参数

    参数:
        engine: 引擎名

    返回:
        bool: 有参数支持返回 True
    """
    return engine in _ENGINE_PARAM_SPECS


def supported_engine_param_names(engine: str) -> str:
    """逗号连接的规范引擎参数名，用于错误消息

    参数:
        engine: 引擎名

    返回:
        str: 如 "language, local_parse_method, page_range"
    """
    specs = _ENGINE_PARAM_SPECS.get(engine, ())
    return ", ".join(sorted(spec.canonical for spec in specs))


def _parse_bool(value: str) -> bool | None:
    """把字符串解析为布尔值，无效返回 None

    参数:
        value: 要解析的字符串

    返回:
        bool | None: True/False，或 None（无效）
    """
    low = value.strip().lower()  # 去空格转小写
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False
    return None  # 既不是真值也不是假值


def _mineru_api_mode_is_local() -> bool:
    """当 MinerU 运行在本地模式时返回 True（未设置时的默认）

    【作用】
    在这里读取（而不是导入 mineru.cache）是为了让本模块保持
    无依赖的叶子模块。镜像 cache._normalize_api_mode：
    任何不是 official 的都被视为本地。

    返回:
        bool: 本地模式返回 True
    """
    return (os.getenv("MINERU_API_MODE", "") or "").strip().lower() != "official"


def _validate_page_range_segments(parts: list[str]) -> list[str]:
    """验证页码范围片段的形状 + MinerU 本地单片段规则

    【作用】
    检查页码范围是否合法：每段必须是 "N" 或 "N-M" 形式，
    页码为正数，范围的结束页 >= 起始页。本地模式只允许单段。

    official 模式原样转发多段列表；local 只接受单个页码/范围
    （镜像 cache.local_page_bounds）。下载时的 local_page_bounds
    仍是最后的保障。

    参数:
        parts: 页码范围片段列表（如 ["1-3", "5"]）

    返回:
        list: 错误消息列表，空列表表示有效
    """
    errors: list[str] = []
    # 逐段验证
    for seg in parts:
        if not _PAGE_SEGMENT_RE.match(seg):
            # 不符合 N 或 N-M 格式
            errors.append(
                f"page_range segment {seg!r} must be a page 'N' or range 'N-M'"
            )
            continue
        if "-" in seg:
            # 范围形式，检查正数和顺序
            left, _, right = seg.partition("-")
            if int(left) < 1 or int(right) < 1:
                errors.append(f"page_range segment {seg!r} must use positive pages")
            elif int(right) < int(left):
                errors.append(f"page_range segment {seg!r} must have end >= start")
        elif int(seg) < 1:
            # 单页，检查正数
            errors.append(f"page_range segment {seg!r} must be a positive page")
    # 本地模式不允许多段
    if not errors and len(parts) > 1 and _mineru_api_mode_is_local():
        errors.append(
            "page_range with MINERU_API_MODE=local supports only a single page "
            "or range such as '1-10'; use MINERU_API_MODE=official for a "
            "multi-segment list"
        )
    return errors


def _coerce_engine_value(
    spec: EngineParamSpec, value: str, *, label: str
) -> tuple[Any, str | None]:
    """验证并把单个引擎参数值强制转换为其规范类型

    【作用】
    检查一个参数值是否合法，并转换为正确的 Python 类型
    （如把 "true" 转为布尔 True）。被文本路径
    （parse_engine_params）和解析字典路径（normalize_engine_params）
    共享，所以两者应用完全相同的规则。对于列表型 page_range，
    value 是已经连接好的逗号字符串。

    返回 ``(coerced, error)``；error 为 None 表示有效。

    参数:
        spec: 参数规格
        value: 原始值字符串
        label: 用于错误消息的标签

    返回:
        元组：(转换后的值, 错误消息或 None)
    """
    # local_parse_method 只送入本地 MinerU 请求 + 签名；
    # official API 既不发送它也不把它折叠进缓存键，所以
    # 在 official 模式下接受它会持久化一个静默无效的指令。
    # 在这里拒绝它（镜像 page_range 的模式规则）。
    if spec.canonical == "local_parse_method" and not _mineru_api_mode_is_local():
        return None, (
            f"{label}: 'local_parse_method' only applies to "
            "MINERU_API_MODE=local (the default); the official API ignores it"
        )
    # 布尔类型
    if spec.kind == "bool":
        parsed = _parse_bool(value)
        if parsed is None:
            return None, (
                f"{label}: value for {spec.canonical!r} must be a boolean "
                f"(true/false), got {value!r}"
            )
        return parsed, None
    # 枚举类型
    if spec.kind == "enum":
        if spec.enum_values is not None and value not in spec.enum_values:
            allowed = ", ".join(sorted(spec.enum_values))
            return None, (
                f"{label}: value for {spec.canonical!r} must be one of "
                f"{allowed}, got {value!r}"
            )
        return value, None
    # 字符串（包括列表型 page_range，其值是逗号连接的字符串）
    if not value:
        return None, f"{label}: value for {spec.canonical!r} must be non-empty"
    # page_range 需要验证页码片段
    if spec.is_list and spec.canonical == "page_range":
        segments = [p.strip() for p in value.split(",")]
        seg_errors = _validate_page_range_segments(segments)
        if seg_errors:
            return None, f"{label}: " + "; ".join(seg_errors)
        return ",".join(segments), None
    return value, None  # 普通字符串直接返回


def parse_engine_params(
    text: str, *, engine: str, label: str
) -> tuple[dict[str, Any], list[str]]:
    """把一个引擎参数块解析为规范、强制转换后的字典

    【作用】
    把像 "page_range=1-3,language=en" 这样的引擎参数字符串
    解析成字典。与分块参数不同，引擎参数不支持裸标志，
    必须是 key=value 形式。列表型 page_range 收集重复的键
    并用逗号连接。

    text 是引擎标记 ``(...)`` 内部的原始文本；engine 是块
    附加的（纯）引擎。返回 ``(canonical_dict, errors)``；别名被
    规范化为规范名，值被强制转换为声明类型（所以 force_ocr
    是真正的 bool）。

    参数:
        text: 参数块文本
        engine: 引擎名
        label: 用于错误消息的标签

    返回:
        元组：(规范参数字典, 错误列表)
    """
    # 查找引擎的参数规格
    by_name = _ENGINE_PARAM_BY_NAME.get(engine)
    if by_name is None:
        # 引擎不接受参数
        if text.strip():
            return {}, [f"{label}: parser engine {engine!r} does not accept parameters"]
        return {}, []

    result: dict[str, Any] = {}        # 结果字典
    list_values: dict[str, list[str]] = {}  # 列表型参数的多个值
    errors: list[str] = []             # 错误列表
    seen: set[str] = set()             # 已出现的参数

    # 按逗号切分各个参数
    for raw in split_top_level(text, ","):
        segment = raw.strip()
        if not segment:
            errors.append(f"{label}: empty parameter")  # 空参数
            continue
        if "=" not in segment:
            # 没有 = 号，检查是否是误用的页码列表
            if _PAGE_SEGMENT_RE.match(segment) and (
                "page_range" in by_name or "pr" in by_name
            ):
                errors.append(
                    f"{label}: page lists must repeat the key, e.g. "
                    "'page_range=1-3,page_range=5' (a comma only separates "
                    "parameters)"
                )
            else:
                errors.append(
                    f"{label}: parameter {segment!r} must be written as "
                    "'key=value' (flag parameters are not supported yet)"
                )
            continue
        # 拆分 key=value
        key, _, value = segment.partition("=")
        key = key.strip()
        value = value.strip()

        # 查找参数规格
        spec = by_name.get(key)
        if spec is None:
            errors.append(
                f"{label}: unknown parameter {key!r} for engine {engine!r}; "
                f"supported parameters: {supported_engine_param_names(engine)}"
            )
            continue
        if any(ch in _VALUE_FORBIDDEN for ch in value):
            # 值含禁止字符
            errors.append(
                f"{label}: value for {spec.canonical!r} may not contain any of "
                "',' '(' ')' ']'"
            )
            continue
        if spec.is_list:
            # 列表型参数，收集值（稍后连接）
            list_values.setdefault(spec.canonical, []).append(value)
            continue
        if spec.canonical in seen:
            # 非列表参数不能重复
            errors.append(f"{label}: parameter {spec.canonical!r} may not be repeated")
            continue
        seen.add(spec.canonical)
        # 强制转换值类型
        coerced, error = _coerce_engine_value(spec, value, label=label)
        if error is not None:
            errors.append(error)
            continue
        result[spec.canonical] = coerced

    # 连接重复键的列表参数，然后强制转换/验证连接后的值。
    for canonical, values in list_values.items():
        spec = by_name[canonical]
        coerced, error = _coerce_engine_value(spec, ",".join(values), label=label)
        if error is not None:
            errors.append(error)
            continue
        result[canonical] = coerced

    return result, errors


def normalize_engine_params(
    engine: str, params: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """规范化 + 验证一个已解析的引擎参数字典

    【作用】
    被管道层使用，那里直接（SDK/API）调用方绕过了路由的
    文本解析。返回一个强制转换后的字典（如 force_ocr 变为
    真正的 bool，page_range 变为验证过的逗号连接字符串），
    这样持久化的内容正好是引擎覆盖接缝消费的内容。接受
    page_range 值为列表或逗号连接字符串。

    参数:
        engine: 引擎名
        params: 已解析的参数字典

    返回:
        元组：(规范参数字典, 错误列表)
    """
    if not params:
        return {}, []  # 空参数
    by_name = _ENGINE_PARAM_BY_NAME.get(engine)
    if by_name is None:
        return {}, [f"parser engine {engine!r} does not accept parameters"]

    result: dict[str, Any] = {}
    errors: list[str] = []
    # 逐个参数验证
    for key, value in params.items():
        spec = by_name.get(str(key))
        if spec is None:
            errors.append(
                f"unknown parameter {key!r} for engine {engine!r}; supported "
                f"parameters: {supported_engine_param_names(engine)}"
            )
            continue
        # 列表型参数接受列表或元组，连接为字符串
        if spec.is_list and isinstance(value, (list, tuple)):
            value = ",".join(str(v).strip() for v in value)
        else:
            value = str(value).strip()
        # 强制转换值类型
        coerced, error = _coerce_engine_value(
            spec, value, label=f"engine parameter {spec.canonical!r}"
        )
        if error is not None:
            errors.append(error)
            continue
        result[spec.canonical] = coerced
    return result, errors


def render_engine_params(
    engine: str, params: Mapping[str, Any]
) -> tuple[str, list[str]]:
    """把解析后的引擎参数字典渲染为规范的内部文本

    【作用】
    与 parse_engine_params 相反：把参数字典转回字符串，
    以便存储到 parse_engine 字段。例如把
    {"page_range": "1-3,5", "language": "en"} 转为
    "page_range=1-3,page_range=5,language=en"。

    返回 ``(inner_text, errors)``，inner_text 是放进 parse_engine
    括号内的 ``key=value,...`` 字符串。先规范化（所以输出总是
    能通过 parse_engine_params 往返）；列表型值输出为重复键，
    布尔输出为 true/false。键排序以保证确定性输出。

    参数:
        engine: 引擎名
        params: 解析后的参数字典

    返回:
        元组：(内部文本, 错误列表)
    """
    # 先规范化参数
    normalized, errors = normalize_engine_params(engine, params)
    if errors:
        return "", errors
    by_name = _ENGINE_PARAM_BY_NAME.get(engine, {})
    parts: list[str] = []  # 收集 key=value 片段
    # 按键名排序逐个渲染
    for canonical in sorted(normalized):
        spec = by_name[canonical]
        value = normalized[canonical]
        if spec.is_list:
            # 列表型：每个段一个重复键
            parts.extend(f"{canonical}={seg}" for seg in str(value).split(","))
        elif spec.kind == "bool":
            # 布尔型：输出 true/false
            parts.append(f"{canonical}={'true' if value else 'false'}")
        else:
            # 其他类型：直接 key=value
            parts.append(f"{canonical}={value}")
    return ",".join(parts), []  # 用逗号连接
