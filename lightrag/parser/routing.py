"""
routing.py - 解析器路由与调度核心

【文件作用】
本文件是解析器的"交通指挥中心"：
当一个文档进来时，决定用哪个解析引擎、哪种处理方式。

【什么是路由（routing）？】
路由就是"选择路径"。就像导航软件根据路况选择最佳路线，
这个模块根据文档类型、用户配置、可用服务，
选择最合适的解析引擎和处理参数。

【核心职责】
1. 解析引擎选择：根据文件后缀和配置选择 native/mineru/docling/legacy
2. 处理选项解析：决定是否处理表格/图片/公式、如何分块
3. 文件名提示解析：从文件名中提取处理偏好（如 "report[chunk_fixed].docx"）
4. 参数验证与默认值填充

【文件名提示（filename hints）】
用户可以在文件名中用方括号指定处理选项，例如：
- "document[skip_kg].pdf"  → 跳过知识图谱构建
- "data[tables].xlsx"      → 处理表格
这让用户无需修改代码就能控制单个文档的处理方式。
"""

# 支持新式类型注解语法（如 str | None）
from __future__ import annotations

import fnmatch  # 文件名模式匹配（支持通配符 * 和 ?）
import os       # 操作系统接口
import re       # 正则表达式（用于解析文件名提示）
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 跨平台路径操作
from typing import Any    # 类型提示（Any 表示任意类型）

# 从常量模块导入默认配置和处理选项
from lightrag.constants import (
    DEFAULT_CHUNK_P_SIZE,            # 默认分块段落大小
    DEFAULT_R_SEPARATORS,            # 默认递归分隔符
    DEFAULT_SENTENCE_SPLIT_REGEX,    # 默认句子切分正则
    FULL_DOCS_FORMAT_LIGHTRAG,       # 完整文档格式：LightRAG 格式
    FULL_DOCS_FORMAT_PENDING_PARSE,  # 完整文档格式：待解析
    FULL_DOCS_FORMAT_RAW,            # 完整文档格式：原始内容
    PARSER_ENGINE_LEGACY,            # 解析引擎：旧版
    PARSER_ENGINE_NATIVE,            # 解析引擎：原生
    PROCESS_OPTION_CHUNK_CHARS,      # 处理选项：按字符分块
    PROCESS_OPTION_CHUNK_FIXED,      # 处理选项：固定大小分块
    PROCESS_OPTION_CHUNK_VECTOR,     # 处理选项：向量语义分块
    PROCESS_OPTION_CHUNK_PARAGRAH,   # 处理选项：段落语义分块
    PROCESS_OPTION_CHUNK_RECURSIVE,  # 处理选项：递归分块
    PROCESS_OPTION_EQUATIONS,        # 处理选项：处理公式
    PROCESS_OPTION_IMAGES,           # 处理选项：处理图片
    PROCESS_OPTION_SKIP_KG,          # 处理选项：跳过知识图谱
    PROCESS_OPTION_TABLES,           # 处理选项：处理表格
    ProcessChunkingOption,           # 分块选项类型
    SUPPORTED_PROCESS_OPTIONS,       # 所有支持的处理选项集合
)
# 从注册表导入引擎查询工具
from lightrag.parser.registry import (
    PARSER_ENGINE_PASSTHROUGH,       # 解析引擎：透传（不处理）
    PARSER_ENGINE_REUSE,             # 解析引擎：复用已解析内容
    engine_endpoint_configured,      # 检查引擎端点是否已配置
    engine_endpoint_requirement,     # 获取引擎的端点需求
    supported_parser_engines,        # 获取支持的解析引擎列表
    suffix_capabilities,             # 获取文件后缀的能力信息
)
# 从参数模式模块导入参数解析工具
from lightrag.parser.param_schema import (
    parse_chunk_params,      # 解析分块参数
    parse_engine_params,     # 解析引擎参数
    render_engine_params,    # 渲染引擎参数
    split_top_level,         # 顶层切分（不拆分括号内的逗号）
    take_paren_block,        # 提取括号块
)
from lightrag.utils import logger, parse_optional_float

import json
from collections.abc import Mapping
from copy import deepcopy

# 尾部解析器提示模式：匹配文件名末尾的 ``.[引擎].扩展名``。
# 第 1 组捕获原始引擎标记（还需 normalize_parser_engine 规范化
# 和 SUPPORTED_PARSER_ENGINES 验证）；第 2 组捕获 ``.扩展名``，
# 以便去除提示时重新拼接。
# 【示例】"report.[mineru].pdf" 会匹配出引擎 "mineru" 和扩展名 ".pdf"
_PARSER_HINT_RE = re.compile(r"\.\[([^\]]*)\](\.[^.]+)$")

# 按文件后缀的默认引擎覆盖，在全局 legacy 回退之前查询。
# .textpack 只能由 native 引擎处理，所以自动路由到那里。
# .md 故意不包含在内——它保持 legacy 默认，像 .docx 一样通过提示或规则选择 native。
_DEFAULT_ENGINE_BY_SUFFIX: dict[str, str] = {"textpack": PARSER_ENGINE_NATIVE}


class ParserRoutingConfigError(ValueError):
    """当 LIGHTRAG_PARSER 环境变量包含无效路由规则时抛出"""


class FilenameParserHintError(ValueError):
    """当文件名解析器提示对摄入无效时抛出"""


def normalize_parser_engine(engine: Any) -> str:
    """规范化引擎提示，如把 mineru-iet 规范为 mineru

    【作用】
    用户可能用各种形式指定引擎（如 "mineru-iet"、"MinerU"、"mineru(page_range=1-3)"），
    这个函数把它们都统一成标准的小写引擎名 "mineru"。

    还会去掉引擎级参数块，所以存储的 parse_engine 如
    ``mineru(page_range=1-3)`` 会解析为纯引擎名 ``mineru``。

    参数:
        engine: 原始引擎字符串（可能是各种形式）

    返回:
        str: 规范化后的引擎名（小写、无参数、无后缀）
    """
    text = str(engine or "").strip()  # 转为字符串并去空格
    paren = text.find("(")  # 查找参数块的开始括号
    if paren != -1:
        text = text[:paren]  # 去掉括号及之后的参数
    # 去掉 "-" 后的后缀（如 mineru-iet → mineru），转小写
    return text.split("-", 1)[0].strip().lower()


def encode_parse_engine(engine: str, engine_params: Mapping[str, Any] | None) -> str:
    """把 (引擎, 引擎参数) 编码为存储的 parse_engine 字段

    【作用】
    把引擎名和参数打包成一个字符串以便存储，例如：
    - 无参数："mineru"
    - 有参数："mineru(page_range=1-3,language=en)"

    没有参数时返回纯引擎名，否则返回 ``引擎(键=值,...)`` 提示语法。
    防御性地规范化参数，无效输入时抛出 ValueError。

    参数:
        engine: 引擎名
        engine_params: 引擎参数字典

    返回:
        str: 编码后的字符串
    """
    # 没有参数，直接返回引擎名
    if not engine_params:
        return engine
    # 渲染参数为字符串
    inner, errors = render_engine_params(engine, engine_params)
    if errors:
        # 参数无效，报错
        raise ValueError(
            f"cannot encode engine parameters for {engine!r}: " + "; ".join(errors)
        )
    # 有参数则拼接为 引擎(参数) 形式
    return f"{engine}({inner})" if inner else engine


def decode_parse_engine(
    value: Any,
) -> tuple[str, dict[str, Any], list[str]]:
    """解码存储的 parse_engine 字段为 (引擎, 参数, 错误)

    【作用】
    与 encode_parse_engine 相反，把存储的字符串拆解回引擎名和参数。
    value 可以是纯引擎名（``mineru``）或编码指令（``mineru(page_range=1-3)``）。

    参数:
        value: 存储的 parse_engine 字符串

    返回:
        元组：(规范引擎名, 参数字典, 错误列表)
        错误列表非空表示格式错误（如括号不匹配）
    """
    raw = str(value or "").strip()  # 转为字符串并去空格
    if not raw:
        return "", {}, []  # 空值，返回空结果
    idx = raw.find("(")  # 查找参数块
    if idx == -1:
        # 没有括号，是纯引擎名
        return normalize_parser_engine(raw), {}, []
    # 提取引擎名（括号前的部分）
    engine = normalize_parser_engine(raw[:idx])
    # 提取括号内的参数块
    inner, after = take_paren_block(raw, idx)
    if inner is None:
        # 括号不匹配
        return engine, {}, [f"unbalanced '(' in parse_engine {raw!r}"]
    if raw[after:].strip():
        # 右括号后还有多余文本
        return engine, {}, [f"unexpected text after ')' in parse_engine {raw!r}"]
    # 解析参数字符串为字典
    params, errors = parse_engine_params(
        inner, engine=engine, label=f"parse_engine {raw!r}"
    )
    return engine, params, errors


# ---------------------------------------------------------------------------
# 每个文件的处理选项 (i/t/e/!/F/R/V/P)
# 【说明】这些单字符选项用于文件名提示，例如：
# i=图片(images) t=表格(tables) e=公式(equations) !=跳过知识图谱
# F=固定分块 R=递归分块 V=向量分块 P=段落分块
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessOptions:
    """process_options 字符串的解码视图

    【什么是 frozen=True？】
    frozen 表示这个数据类是"冻结的"（不可变），
    创建后不能修改其字段，像常量一样安全。

    【字段说明】
    raw 字符串原样保留（含重复和顺序）用于存储/审计；
    布尔标志反映去重后的逻辑状态，供管道使用。
    """

    raw: str = ""  # 原始选项字符串
    images: bool = False      # 是否处理图片
    tables: bool = False      # 是否处理表格
    equations: bool = False   # 是否处理公式
    skip_kg: bool = False     # 是否跳过知识图谱构建
    chunking: ProcessChunkingOption = PROCESS_OPTION_CHUNK_FIXED  # 分块策略（默认固定）

    @property
    def chunking_explicit(self) -> bool:
        """判断 raw 是否真的包含分块选择字符

        【作用】
        区分"用户明确选择了某种分块策略"和
        "没有提供分块选择器——管道用了默认值"。
        chunking 字段本身无法区分这两种情况，
        因为两种情况下它都会回退到固定分块。

        返回:
            bool: 用户明确指定了分块策略返回 True
        """
        # 检查 raw 中是否包含任何分块选项字符
        return any(c in PROCESS_OPTION_CHUNK_CHARS for c in self.raw)


_PROCESS_OPTION_DEFAULT = ProcessOptions()  # 默认处理选项（全为 False，固定分块）


def sanitize_process_options(options: Any) -> str:
    """从选项字符串中去掉不支持的字符/连字符/空格

    【作用】
    清理用户输入的选项字符串，只保留有效字符。
    原样返回原始标记顺序（不去重、不重排），
    以便在磁盘上保留用户的原始意图。
    无效字符被静默丢弃——调用方应该已经验证过。

    参数:
        options: 原始选项字符串

    返回:
        str: 只含有效字符的字符串
    """
    if not options:
        return ""
    # 只保留 SUPPORTED_PROCESS_OPTIONS 中的字符
    return "".join(ch for ch in str(options) if ch in SUPPORTED_PROCESS_OPTIONS)


def validate_process_options(
    options: str, *, label: str = "process options"
) -> list[str]:
    """验证选项字符串，返回错误消息列表；有效则返回空列表

    参数:
        options: 要验证的选项字符串
        label: 用于错误消息的标签名

    返回:
        list: 错误消息列表，空列表表示有效
    """
    errors: list[str] = []
    if not options:
        return errors  # 空选项有效
    seen_chunkers: list[str] = []  # 记录出现的分块选择器
    for ch in options:
        # 跳过空格和连字符
        if ch in (" ", "-"):
            continue
        # 不支持的字符，记录错误
        if ch not in SUPPORTED_PROCESS_OPTIONS:
            errors.append(f"{label} contains unsupported character {ch!r}")
            continue
        # 记录分块选择器（去重）
        if ch in PROCESS_OPTION_CHUNK_CHARS and ch not in seen_chunkers:
            seen_chunkers.append(ch)
    # 只能有一种分块模式
    if len(seen_chunkers) > 1:
        errors.append(
            f"{label} specifies multiple chunking modes "
            f"({'/'.join(seen_chunkers)}); pick one of "
            f"{PROCESS_OPTION_CHUNK_FIXED}/{PROCESS_OPTION_CHUNK_RECURSIVE}/{PROCESS_OPTION_CHUNK_VECTOR}/{PROCESS_OPTION_CHUNK_PARAGRAH}"
        )
    return errors


def parse_process_options(options: Any) -> ProcessOptions:
    """把处理选项字符串解码为 ProcessOptions 视图

    【作用】
    把像 "itF" 这样的字符串解析成结构化的选项对象：
    i=图片, t=表格, F=固定分块。

    参数:
        options: 选项字符串

    返回:
        ProcessOptions: 解码后的选项对象
    """
    # 先清理选项字符串
    raw = sanitize_process_options(options)
    if not raw:
        return _PROCESS_OPTION_DEFAULT  # 空选项返回默认值
    chars = set(raw)  # 转为集合便于查找
    chunking: ProcessChunkingOption = PROCESS_OPTION_CHUNK_FIXED  # 默认固定分块
    # 选择遇到的第一个分块选择器（validate 已在上游过滤重复）
    for ch in raw:
        if ch in PROCESS_OPTION_CHUNK_CHARS:
            chunking = ch  # type: ignore[assignment]
            break
    # 构造 ProcessOptions 对象
    return ProcessOptions(
        raw=raw,
        images=PROCESS_OPTION_IMAGES in chars,      # 是否含 i
        tables=PROCESS_OPTION_TABLES in chars,      # 是否含 t
        equations=PROCESS_OPTION_EQUATIONS in chars,  # 是否含 e
        skip_kg=PROCESS_OPTION_SKIP_KG in chars,    # 是否含 !
        chunking=chunking,
    )


# ---------------------------------------------------------------------------
# 每个分块器的参数快照 (chunk_options) —— 对应 ProcessOptions 中的
# F/R/V/P 选择器。process_options 选择策略；chunk_options 携带
# 所选策略读取的参数。
#
# 存储形状：持久化到 full_docs[doc_id]['chunk_options'] 的每文档快照
# 只携带 process_options 所选分块策略的子字典——其他策略的参数
# 被丢弃，因为处理时永远不会用到。重新解析文档会同时覆盖
# process_options 和 chunk_options。
# ---------------------------------------------------------------------------


# 策略选择器 (F/R/V/P) → 快照子字典键。这是精简 chunk_options 形状的
# 唯一权威来源——resolve_chunk_options 用它选择保留哪个策略块，
# slim_chunk_options 用它把调用方提供的字典投影到所选策略。
_CHUNK_STRATEGY_KEYS: dict[str, str] = {
    PROCESS_OPTION_CHUNK_FIXED: "fixed_token",          # F → 固定 token 分块
    PROCESS_OPTION_CHUNK_RECURSIVE: "recursive_character",  # R → 递归字符分块
    PROCESS_OPTION_CHUNK_VECTOR: "semantic_vector",     # V → 语义向量分块
    PROCESS_OPTION_CHUNK_PARAGRAH: "paragraph_semantic",  # P → 段落语义分块
}


def chunk_strategy_key(process_options: Any) -> str:
    """返回 process_options 对应的 chunk_options 子字典键

    【作用】
    根据处理选项决定使用哪个分块策略的参数块。
    例如选项含 "F" → 返回 "fixed_token"（固定分块的参数键）。

    接受原始选项字符串或 ProcessOptions 对象。
    没有分块选择器时回退到 "fixed_token"——F 是默认策略，
    文件分块调度器在 chunking_explicit 为 False 时会运行
    旧版 chunking_func，它默认就是固定 token 分块，
    读取的也是同一个子字典。

    参数:
        process_options: 选项字符串或 ProcessOptions 对象

    返回:
        str: 分块策略对应的子字典键（如 "fixed_token"）
    """
    # 判断传入的是对象还是字符串
    if isinstance(process_options, ProcessOptions):
        strategy = process_options.chunking  # 直接取分块策略字段
    else:
        # 字符串则先解析成对象再取策略
        strategy = parse_process_options(process_options).chunking
    # 查表得到子字典键，找不到就用默认的 fixed_token
    return _CHUNK_STRATEGY_KEYS.get(strategy, "fixed_token")


def slim_chunk_options(
    snapshot: Mapping[str, Any] | None,
    process_options: Any = "",
) -> dict[str, Any]:
    """把（可能完整的）分块器快照精简为当前激活策略的参数

    【作用】
    分块器配置可能包含所有策略的参数（fixed/recursive/vector/paragraph），
    但实际只会用到一种。这个函数只保留：
    1. 顶层的 chunk_token_size（全局分块大小）
    2. 当前策略对应的那一个子字典
    其他策略的参数全部丢弃，节省存储空间。

    【幂等性】
    幂等意味着多次执行结果相同：如果快照已经精简过且键匹配，
    会原样通过（深拷贝以保证隔离）。当输入中缺少匹配的策略块时，
    用空字典代替，保证下游消费者总能看到一个字典形状的槽位。

    【策略专属默认值回填】
    对 paragraph_semantic（段落语义分块），返回前保证有 chunk_token_size：
    优先级为 调用方提供的值 > CHUNK_P_SIZE 环境变量 > DEFAULT_CHUNK_P_SIZE。
    这是所有入队路径都会经过的唯一"咽喉点"——无论是
    resolve_chunk_options 路径（从 addon_params 构建）还是
    直接的 chunk_options= 关键字参数路径，都流经此处，
    所以回填无法被运行时的 addon_params 修改或省略 P 槽位的
    显式 chunk_options 绕过。P 绝不能继承顶层 chunk_token_size
    （全局 CHUNK_SIZE / 旧版构造函数）——段落语义合并需要比
    全局默认更多的余量。

    参数:
        snapshot: 分块器配置快照字典
        process_options: 处理选项（决定保留哪个策略）

    返回:
        dict: 精简后的配置字典
    """
    key = chunk_strategy_key(process_options)  # 确定当前策略的子字典键
    src: Mapping[str, Any] = snapshot or {}    # 空快照用空字典代替
    result: dict[str, Any] = {}                # 准备结果字典
    # 保留顶层的 chunk_token_size（如果存在）
    if "chunk_token_size" in src:
        result["chunk_token_size"] = deepcopy(src["chunk_token_size"])
    # 只保留当前策略的子字典（深拷贝避免共享引用）
    result[key] = deepcopy(dict(src.get(key) or {}))
    # 段落语义策略需要特殊处理
    if key == "paragraph_semantic":
        # 保证有 chunk_token_size 槽位
        if "chunk_token_size" not in result[key]:
            p_size_raw = os.getenv("CHUNK_P_SIZE")  # 读环境变量
            result[key]["chunk_token_size"] = (
                int(p_size_raw) if p_size_raw is not None else DEFAULT_CHUNK_P_SIZE
            )
        # 在这里镜像 CHUNK_P_DROP_REFERENCES 环境变量的默认值——
        # 这是所有入队路径都经过的唯一咽喉点，所以运行时的
        # addon_params 修改或省略该槽位的显式 chunk_options 仍会
        # 拿到环境变量默认值。setdefault 保留调用方提供的值
        # （提示/addon/关键字参数）。检测调优旋钮（尾部窗口/
        # 标题前缀）不会被快照——分块器在运行时实时从环境变量读取。
        if os.getenv("CHUNK_P_DROP_REFERENCES") is not None:
            result[key].setdefault(
                "drop_references", _env_bool("CHUNK_P_DROP_REFERENCES")
            )
    return result


def _env_optional_str(key: str) -> str | None:
    """读取环境变量为字符串，把空值/'None' 折叠为 None

    【作用】
    读取环境变量，但如果值是空字符串或字面量 "None"，
    就当作"未设置"返回 None，方便后续判断。

    参数:
        key: 环境变量名

    返回:
        str | None: 环境变量值，或 None（未设置/空）
    """
    raw = os.getenv(key)  # 读取环境变量
    if raw is None:
        return None  # 未设置
    stripped = raw.strip()  # 去掉首尾空格
    # 空字符串或 "none"（不区分大小写）都视为未设置
    if not stripped or stripped.lower() == "none":
        return None
    return raw  # 返回原始值（保留内部空格）


def _env_bool(key: str, default: bool = False) -> bool:
    """读取环境变量为布尔值

    【作用】
    把环境变量的字符串值解释为 True/False。
    像 "1"、"true"、"yes"、"on" 这类值被视为 True。

    参数:
        key: 环境变量名
        default: 未设置时的默认值

    返回:
        bool: 解释后的布尔值
    """
    raw = os.getenv(key)  # 读取环境变量
    if raw is None:
        return default  # 未设置返回默认值
    # 去空格转小写后，检查是否在"真值"列表中
    return raw.strip().lower() in ("1", "true", "yes", "on", "t", "y")


def default_chunker_config() -> dict[str, Any]:
    """为每个内置分块器快照"策略专属"的环境变量驱动默认值

    【作用】
    构建一个按策略分组的配置字典，每个策略的子字典键
    镜像该策略的关键字参数签名（这样 resolve_chunk_options
    可以直接把它们展开传入分块器调用）。

    【来源/优先级说明】
    这个函数只读取"策略专属"环境变量（CHUNK_F_SIZE、
    CHUNK_F_OVERLAP_SIZE、CHUNK_R_SIZE、CHUNK_R_OVERLAP_SIZE、
    CHUNK_R_SEPARATORS、CHUNK_V_SIZE、CHUNK_V_*、
    CHUNK_P_SIZE、CHUNK_P_OVERLAP_SIZE、CHUNK_F_SPLIT_BY_CHARACTER 等）。
    它不读取旧版顶层环境变量 CHUNK_SIZE / CHUNK_OVERLAP_SIZE，
    并且故意在策略专属环境变量未设置时省略 chunk_overlap_token_size——
    留空槽位是一个信号，让 LightRAG._apply_chunk_size_overlay
    按顺序应用旧版构造函数字段（LightRAG(chunk_overlap_token_size=…)）
    最后才是旧版 CHUNK_OVERLAP_SIZE 环境变量。顶层 chunk_token_size
    同理——overlay 从 LightRAG(chunk_token_size=…) 然后 CHUNK_SIZE 环境变量填充。
    最终优先级（高→低）：addon_params 显式值 > 策略环境变量
    > 旧版构造函数字段 > 旧版环境变量。

    在实例创建时通过 lightrag.addon_params.default_addon_params 读取；
    用户可以在运行时修改 addon_params['chunker'] 来改变后续入队
    文档的默认值（已入队的文档持有冻结的
    full_docs[doc_id]['chunk_options'] 快照）。

    返回:
        dict: 按策略分组的分块器默认配置
    """
    # 初始化配置字典，包含四种分块策略
    config: dict[str, Any] = {
        # 固定 token 分块策略
        "fixed_token": {
            "split_by_character": _env_optional_str("CHUNK_F_SPLIT_BY_CHARACTER"),
            "split_by_character_only": _env_bool(
                "CHUNK_F_SPLIT_BY_CHARACTER_ONLY", False
            ),
        },
        # 递归字符分块策略
        "recursive_character": {
            # 默认分隔符包含中日韩（CJK）句末标点，
            # 这样中文/混合语言文档会在语义边界切分，
            # 而不是退化到字符级切分。
            # 层叠顺序的理由见 constants.DEFAULT_R_SEPARATORS。
            "separators": json.loads(
                os.getenv("CHUNK_R_SEPARATORS", json.dumps(list(DEFAULT_R_SEPARATORS)))
            ),
        },
        # 语义向量分块策略
        "semantic_vector": {
            "breakpoint_threshold_type": os.getenv(
                "CHUNK_V_BREAKPOINT_THRESHOLD_TYPE", "percentile"
            ),
            "breakpoint_threshold_amount": parse_optional_float(
                os.getenv("CHUNK_V_BREAKPOINT_THRESHOLD_AMOUNT")
            ),
            "buffer_size": int(os.getenv("CHUNK_V_BUFFER_SIZE", "1")),
            # 默认值扩展了 LangChain 仅支持英文的句子切分器，
            # 加入了 CJK 终止符，这样 SemanticChunker 才能在
            # 中文输入上找到句子边界。如果需要不同的语言混合，
            # 可按部署覆盖。
            "sentence_split_regex": os.getenv(
                "CHUNK_V_SENTENCE_SPLIT_REGEX", DEFAULT_SENTENCE_SPLIT_REGEX
            ),
        },
        # 段落语义分块策略（初始为空，后面填充）
        "paragraph_semantic": {},
    }

    # 只处理策略专属的 overlap（重叠）环境变量——未设置时留空槽位，
    # 这样 overlay 能检测来源并从旧版层级（构造函数字段→
    # CHUNK_OVERLAP_SIZE 环境变量）填充。
    f_overlap_raw = os.getenv("CHUNK_F_OVERLAP_SIZE")
    if f_overlap_raw is not None:
        config["fixed_token"]["chunk_overlap_token_size"] = int(f_overlap_raw)
    r_overlap_raw = os.getenv("CHUNK_R_OVERLAP_SIZE")
    if r_overlap_raw is not None:
        config["recursive_character"]["chunk_overlap_token_size"] = int(r_overlap_raw)
    p_overlap_raw = os.getenv("CHUNK_P_OVERLAP_SIZE")
    if p_overlap_raw is not None:
        config["paragraph_semantic"]["chunk_overlap_token_size"] = int(p_overlap_raw)

    # P 策略携带自己的 chunk_token_size 覆盖，这样段落语义合并
    # 目标可以不同于全局 CHUNK_SIZE（例如标题对齐的分块可能
    # 想要更大的上限）。与 R/V 不同，这个槽位总是被填充——
    # 当 CHUNK_P_SIZE 未设置时用 DEFAULT_CHUNK_P_SIZE（2000），
    # 而不是让调度器回退到全局 CHUNK_SIZE（1200）：段落语义
    # 合并需要比全局默认更多的余量来把相关段落保持在一起，
    # 静默继承较小的全局上限会违背该策略的初衷。
    p_size_raw = os.getenv("CHUNK_P_SIZE")
    config["paragraph_semantic"]["chunk_token_size"] = (
        int(p_size_raw) if p_size_raw is not None else DEFAULT_CHUNK_P_SIZE
    )

    # F/R/V 策略同样携带自己的可选 chunk_token_size 覆盖
    # （固定 token 可能想要部署专属的窗口，递归字符切分
    # 较小的目标，语义向量聚类较大的建议上限）。与 P 相同的
    # 槽位省略约定：环境变量未设置时留空槽位，这样策略
    # 在消费时继承顶层 chunk_token_size 回退。
    f_size_raw = os.getenv("CHUNK_F_SIZE")
    if f_size_raw is not None:
        config["fixed_token"]["chunk_token_size"] = int(f_size_raw)
    r_size_raw = os.getenv("CHUNK_R_SIZE")
    if r_size_raw is not None:
        config["recursive_character"]["chunk_token_size"] = int(r_size_raw)
    v_size_raw = os.getenv("CHUNK_V_SIZE")
    if v_size_raw is not None:
        config["semantic_vector"]["chunk_token_size"] = int(v_size_raw)

    return config


def resolve_chunk_options(
    addon_params: Mapping[str, Any] | None,
    *,
    process_options: Any = "",
    split_by_character: str | None = None,
    split_by_character_only: bool = False,
) -> dict[str, Any]:
    """构建每文档的精简 chunk_options 快照

    【作用】
    从 addon_params['chunker'] 读取分块器配置，如果 addon-params
    映射缺失或未填充则回退到新建的 default_chunker_config，
    然后只保留 process_options 所选策略的参数（其他策略的
    子字典被丢弃——处理时永远不会用到）。投影规则见
    slim_chunk_options，策略→子字典映射见 chunk_strategy_key
    （默认 F → fixed_token）。

    【F 运行时参数覆盖】
    来自 LightRAG.ainsert 的 F 运行时参数仅在激活策略是 F 时
    覆盖 fixed_token 子字典——对 R/V/P 这些参数没有槽位可落，
    会被静默丢弃：
      - split_by_character 在非 None 时覆盖环境变量。
        None（签名默认）表示"使用环境变量/addon_params 默认值"。
      - split_by_character_only 在为 True 时覆盖环境变量。
        False（签名默认）表示"使用默认值"——用位置默认值无法
        干净地区分"未设置"和"显式 False"，所以除非调用方主动
        选择，否则环境变量获胜。

    返回的快照是独立的深拷贝：修改它不会影响后续的解析。

    参数:
        addon_params: 附加参数映射（含 chunker 配置）
        process_options: 处理选项（决定选哪个策略）
        split_by_character: F 策略的按字符切分符
        split_by_character_only: F 策略是否仅按字符切分

    返回:
        dict: 精简后的分块选项快照
    """
    # 尝试从 addon_params 中提取 chunker 配置
    src: Mapping[str, Any] | None = None
    if isinstance(addon_params, Mapping):
        candidate = addon_params.get("chunker")
        if isinstance(candidate, Mapping):
            src = candidate
    # 没有配置则用默认配置
    if src is None:
        src = default_chunker_config()

    # 精简为当前策略的参数
    snapshot = slim_chunk_options(src, process_options)
    # 仅当策略是 fixed_token 时应用 F 运行时参数覆盖
    if chunk_strategy_key(process_options) == "fixed_token":
        fixed = snapshot["fixed_token"]
        if split_by_character is not None:
            fixed["split_by_character"] = split_by_character
        if split_by_character_only:
            fixed["split_by_character_only"] = True
    # P 策略的 chunk_token_size 回填在 slim_chunk_options 中——
    # 那是所有入队路径共享的唯一咽喉点（这个函数和
    # _chunk_options_at 中直接的 chunk_options= 关键字参数路径）。
    return snapshot


def _extract_param_blocks(
    inner: str,
) -> tuple[str, str | None, dict[str, str], list[str]]:
    """从提示/规则内部字符串中剥离 ``(...)`` 参数块

    【作用】
    文件名提示可能包含参数块，如 "mineru(page_range=1-3)-F(size=500)"。
    这个函数把参数块从字符串中拆出来，分别归类为
    引擎级参数和分块策略级参数。

    返回 ``(stripped, engine_param_text, chunk_param_texts, errors)``：

    * ``stripped`` 是移除了所有参数块的 inner，这样现有的
      引擎/选择器解析（split_engine_and_options、
      _rule_engine_and_options、validate_process_options）能在
      无参数字符串上运行，旧版行为逐字保留。
    * ``engine_param_text`` 是引擎级 ``(...)`` 块内部的文本
      （在引擎/选项 ``-`` 之前），存在时返回，否则 None。
      第一阶段不接受引擎参数；调用方会拒绝它们。
    * ``chunk_param_texts`` 把每个分块选择器字符（F/R/V/P）
      映射到紧跟其后的块的原始文本。
    * ``errors`` 收集结构问题（括号不平衡、块不跟在分块策略后、
      一个字符上有重复块）。

    无参数的 inner 原样返回 ``(inner, None, {}, [])``。

    参数:
        inner: 括号提示的内部字符串

    返回:
        元组：(去参数字符串, 引擎参数文本, 分块参数字典, 错误列表)
    """
    out: list[str] = []          # 收集去除参数块后的字符
    engine_param: str | None = None  # 引擎级参数文本
    chunk_params: dict[str, str] = {}  # 分块选择器→参数文本
    errors: list[str] = []       # 错误消息列表
    i = 0                        # 当前扫描位置
    n = len(inner)               # 字符串总长度
    seen_dash = False            # 是否已遇到 "-" 分隔符
    prev_meaningful: str | None = None  # 上一个有意义的字符
    # 逐字符扫描整个字符串
    while i < n:
        ch = inner[i]
        if ch == "(":
            # 遇到参数块开始，提取整个括号块
            block, nxt = take_paren_block(inner, i)
            if block is None:
                # 括号不平衡，报错并保留剩余文本
                errors.append(f"unbalanced '(' in {inner!r}")
                out.append(inner[i:])
                break
            if seen_dash and prev_meaningful in PROCESS_OPTION_CHUNK_CHARS:
                # 在 "-" 之后且紧跟分块选择器 → 分块级参数
                if prev_meaningful in chunk_params:
                    errors.append(
                        f"chunk strategy {prev_meaningful!r} has more than one "
                        "parameter block"
                    )
                else:
                    chunk_params[prev_meaningful] = block
            elif not seen_dash and prev_meaningful is not None:
                # 在 "-" 之前 → 引擎级块，如 mineru(page_range=1-3)
                if engine_param is not None:
                    errors.append("parser engine has more than one parameter block")
                else:
                    engine_param = block
            else:
                # 参数块没有跟在有效字符后，报错
                errors.append(
                    f"parameters '({block})' must follow a chunk strategy (F/R/V/P)"
                )
            i = nxt  # 跳过整个参数块
            prev_meaningful = None
            continue
        out.append(ch)  # 普通字符保留
        if ch == "-":
            seen_dash = True  # 标记遇到了分隔符
        if ch != " ":
            prev_meaningful = ch  # 更新上一个有意义字符
        i += 1
    return "".join(out), engine_param, chunk_params, errors


def _parse_chunk_param_texts(
    chunk_param_texts: dict[str, str], *, label: str
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """把原始分块参数块文本解析为规范的每选择器字典

    【作用】
    上一步提取出的参数块还是原始文本（如 "size=500,overlap=50"），
    这个函数把它们解析成真正的字典（如 {"size": 500, "overlap": 50}）。

    返回 ``(chunk_params, errors)``；chunk_params 只包含
    块解析为非空字典的选择器。

    参数:
        chunk_param_texts: 选择器→参数文本的映射
        label: 用于错误消息的标签

    返回:
        元组：(解析后的参数字典, 错误列表)
    """
    chunk_params: dict[str, dict[str, Any]] = {}  # 结果字典
    errors: list[str] = []  # 错误列表
    # 逐个选择器解析参数文本
    for selector, text in chunk_param_texts.items():
        parsed, perrors = parse_chunk_params(
            text, selector=selector, label=f"{label} chunk strategy {selector!r}"
        )
        errors.extend(perrors)  # 收集错误
        if parsed:
            chunk_params[selector] = parsed  # 只保留非空结果
    return chunk_params, errors


def split_engine_and_options(bracket_inner: str) -> tuple[str | None, str]:
    """把括号提示内部字符串分解为 ``(engine, options)``

    【作用】
    文件名提示的方括号内容可能有三种格式：
    - "ENGINE-OPTIONS"：第一个 "-" 前的部分是引擎，其余是选项
    - "ENGINE"：整体匹配支持的引擎名
    - "-OPTIONS"：开头的 "-" 标记这是纯选项提示（无引擎）

    参数:
        bracket_inner: 方括号内的字符串

    返回:
        元组：(引擎名或 None, 选项字符串)
    """
    inner = (bracket_inner or "").strip()  # 去空格
    if not inner:
        return None, ""  # 空内容

    # 以 "-" 开头 → 纯选项提示
    if inner.startswith("-"):
        return None, inner[1:].strip()

    # 含 "-" → 尝试拆分引擎和选项
    if "-" in inner:
        head, _, tail = inner.partition("-")  # 按第一个 "-" 切分
        engine_candidate = normalize_parser_engine(head)
        if engine_candidate in supported_parser_engines():
            return engine_candidate, tail.strip()  # 引擎有效
        return None, ""  # 引擎无效

    # 无 "-" → 整体作为引擎名
    engine_candidate = normalize_parser_engine(inner)
    if engine_candidate in supported_parser_engines():
        return engine_candidate, ""
    return None, ""  # 不是有效引擎


def parser_suffix(file_path: str | Path) -> str:
    """提取文件后缀（不含点，小写）

    【示例】"report.PDF" → "pdf"

    参数:
        file_path: 文件路径

    返回:
        str: 小写的文件后缀（如 "pdf"、"docx"）
    """
    return Path(file_path).suffix.lower().lstrip(".")


def parser_engine_supports_suffix(engine: str, suffix: str) -> bool:
    """检查引擎是否支持指定的文件后缀

    参数:
        engine: 引擎名
        suffix: 文件后缀

    返回:
        bool: 支持返回 True
    """
    return suffix.lower().lstrip(".") in suffix_capabilities(engine)


def parser_engine_endpoint_configured(engine: str) -> bool:
    """检查引擎的外部服务端点是否已配置

    【说明】端点能力信息在注册表的 ParserSpec 上（唯一来源）。
    外部解析器（mineru/docling）需要配置 HTTP 服务地址才能用。

    参数:
        engine: 引擎名

    返回:
        bool: 端点已配置返回 True
    """
    return engine_endpoint_configured(engine)


def parser_engine_endpoint_requirement(engine: str) -> str | None:
    """获取引擎需要的端点环境变量名

    参数:
        engine: 引擎名

    返回:
        str | None: 需要的环境变量名，不需要端点则返回 None
    """
    return engine_endpoint_requirement(engine)


def _engine_is_usable(
    engine: str,
    suffix: str,
    *,
    require_external_endpoint: bool,
) -> bool:
    """检查引擎对指定文件是否可用

    【作用】
    一个引擎要可用，必须同时满足三个条件：
    1. 是支持的引擎
    2. 支持该文件后缀
    3. （如果需要外部端点）端点已配置

    参数:
        engine: 引擎名
        suffix: 文件后缀
        require_external_endpoint: 是否要求外部端点已配置

    返回:
        bool: 可用返回 True
    """
    if engine not in supported_parser_engines():
        return False  # 不支持的引擎
    if not parser_engine_supports_suffix(engine, suffix):
        return False  # 不支持该后缀
    if require_external_endpoint and not parser_engine_endpoint_configured(engine):
        return False  # 需要端点但未配置
    return True  # 全部满足，可用


def _filename_hint_match(
    file_path: str | Path,
) -> tuple[re.Match[str], str, str, dict[str, dict[str, Any]], dict[str, Any]] | None:
    """在文件名中定位支持的 ``[hint]`` 片段

    【作用】
    检查文件名末尾是否有像 ".[mineru-it].pdf" 这样的提示，
    并解析出引擎、选项、分块参数、引擎参数。

    当括号内容是根据规范识别的提示时，返回
    ``(match, engine_or_empty, options, chunk_params, engine_params)``；
    否则返回 None。chunk_params 把分块选择器字符映射到其规范
    参数字典；engine_params 是引擎标记块的规范参数（提示没有
    参数时为空）。这个底层辅助函数保持不抛异常，因为扫描分组
    和文件名规范化需要尽力而为的分类器。摄入入口必须调用
    resolve_parser_directives，它会验证格式错误的提示并招出
    异常而不是回退。

    参数:
        file_path: 文件路径

    返回:
        元组或 None：(正则匹配, 引擎名, 选项, 分块参数, 引擎参数)
    """
    basename = Path(file_path).name  # 取文件名（不含目录）
    m = _PARSER_HINT_RE.search(basename)  # 查找提示模式
    if not m:
        return None  # 没有提示
    raw_inner = m.group(1).strip()  # 提取括号内容
    # "-" 后面什么都没有 → 无效
    if raw_inner.startswith("-") and not raw_inner[1:].strip():
        return None

    # 剥离参数块，分别提取引擎参数和分块参数
    inner, engine_param, chunk_param_texts, struct_errors = _extract_param_blocks(
        raw_inner
    )
    label = f"filename hint {m.group(0)!r}"
    if struct_errors:
        # 结构错误，警告并忽略提示
        logger.warning(
            f"[parser_routing] ignoring {label} in {basename!r}: "
            f"{'; '.join(struct_errors)}"
        )
        return None
    inner = inner.strip()

    # "-" 在中间但后面为空 → 无效
    if (
        "-" in inner
        and not inner.startswith("-")
        and not inner.partition("-")[2].strip()
    ):
        return None
    engine, options = split_engine_and_options(inner)  # 拆分引擎和选项
    if options:
        # 验证选项字符串
        option_errors = validate_process_options(options)
        if option_errors:
            logger.warning(
                f"[parser_routing] ignoring {label} in {basename!r}: "
                f"{'; '.join(option_errors)}"
            )
            return None
    # 解析分块参数文本为字典
    chunk_params, param_errors = _parse_chunk_param_texts(
        chunk_param_texts, label=label
    )
    engine_params: dict[str, Any] = {}
    if engine_param is not None:
        # 解析引擎参数
        engine_params, eparam_errors = parse_engine_params(
            engine_param, engine=engine or "", label=label
        )
        param_errors = [*param_errors, *eparam_errors]
    if param_errors:
        logger.warning(
            f"[parser_routing] ignoring {label} in {basename!r}: "
            f"{'; '.join(param_errors)}"
        )
        return None
    # 引擎有效 → 返回完整结果
    if engine in supported_parser_engines():
        return m, engine, options, chunk_params, engine_params
    # 无引擎但有选项/分块参数 → 返回空引擎名
    if engine is None and (options or chunk_params):
        return m, "", options, chunk_params, engine_params
    return None


def _validate_filename_hint_for_resolution(
    file_path: str | Path,
    *,
    require_external_endpoint: bool,
) -> None:
    """在摄入入口对格式错误的文件名提示快速失败

    【作用】
    与 _filename_hint_match 的"尽力而为"不同，这个函数在
    提示无效时会抛出异常，让用户立即知道文件名写错了。
    用于文档摄入入口（上传/插入）的严格验证。

    参数:
        file_path: 文件路径
        require_external_endpoint: 是否要求外部端点已配置

    异常:
        FilenameParserHintError: 提示格式错误时抛出
    """
    basename = Path(file_path).name  # 取文件名
    m = _PARSER_HINT_RE.search(basename)  # 查找提示
    if not m:
        return  # 没有提示，无需验证

    inner = m.group(1)  # 括号内容
    errors: list[str] = []  # 错误列表

    # 空提示 → 报错
    if not inner.strip():
        errors.append(f"filename hint {m.group(0)!r} is empty")
        raise FilenameParserHintError(
            f"Invalid filename parser hint in {basename!r}: " + "; ".join(errors)
        )

    # 先剥离并验证参数块；下面的引擎/选择器分支
    # 然后在无参数字符串上运行，与之前完全一致。
    hint_label = f"filename hint {m.group(0)!r}"
    inner, engine_param, chunk_param_texts, struct_errors = _extract_param_blocks(inner)
    errors.extend(f"{hint_label}: {msg}" for msg in struct_errors)
    _, param_errors = _parse_chunk_param_texts(chunk_param_texts, label=hint_label)
    errors.extend(param_errors)
    # 引擎参数验证推迟到下面解析出 engine 之后。

    engine: str | None = None
    options = ""

    if inner.startswith("-"):
        # 纯选项提示
        options = inner[1:].strip()
        if not options:
            errors.append(f"filename hint {m.group(0)!r} has empty process options")
        else:
            errors.extend(
                validate_process_options(
                    options,
                    label=f"filename hint {m.group(0)!r} options",
                )
            )
    elif "-" in inner:
        # 引擎-选项格式
        engine_name, _, options = inner.partition("-")
        engine = normalize_parser_engine(engine_name)
        if engine not in supported_parser_engines():
            supported = ", ".join(sorted(supported_parser_engines()))
            errors.append(
                f"filename hint {m.group(0)!r} uses unsupported parser engine "
                f"{engine_name.strip()!r}; supported engines: {supported}"
            )
        elif not options.strip():
            errors.append(f"filename hint {m.group(0)!r} has empty process options")
        else:
            errors.extend(
                validate_process_options(
                    options,
                    label=f"filename hint {m.group(0)!r} options",
                )
            )
    else:
        # 纯引擎名格式
        engine = normalize_parser_engine(inner)
        if engine not in supported_parser_engines():
            supported = ", ".join(sorted(supported_parser_engines()))
            message = (
                f"filename hint {m.group(0)!r} uses unsupported parser engine "
                f"{inner.strip()!r}; supported engines: {supported}"
            )
            # 如果看起来像选项（都是选项字符），给出提示
            if all(ch in SUPPORTED_PROCESS_OPTIONS or ch == " " for ch in inner):
                message += (
                    "; options-only filename hints must start with '-' "
                    f"(use '[-{inner.strip()}]' instead)"
                )
            errors.append(message)

    # 验证引擎参数
    if engine_param is not None:
        _, e_perrors = parse_engine_params(
            engine_param, engine=engine or "", label=hint_label
        )
        errors.extend(e_perrors)

    # 验证引擎是否支持该后缀以及端点是否配置
    if engine in supported_parser_engines():
        suffix = parser_suffix(file_path)
        if not parser_engine_supports_suffix(engine, suffix):
            supported_suffixes = ", ".join(sorted(suffix_capabilities(engine)))
            errors.append(
                f"filename hint {m.group(0)!r} uses parser engine {engine!r} "
                f"for unsupported suffix {suffix!r}; supported suffixes: "
                f"{supported_suffixes}"
            )
        endpoint_req = parser_engine_endpoint_requirement(engine)
        if (
            require_external_endpoint
            and endpoint_req
            and not parser_engine_endpoint_configured(engine)
        ):
            errors.append(
                f"filename hint {m.group(0)!r} requires {endpoint_req} to be configured"
            )

    # 有错误则抛出异常
    if errors:
        raise FilenameParserHintError(
            f"Invalid filename parser hint in {basename!r}: " + "; ".join(errors)
        )


def filename_parser_hint(file_path: str | Path) -> str | None:
    """返回从文件名提示推断出的引擎，没有则返回 None

    参数:
        file_path: 文件路径

    返回:
        str | None: 引擎名或 None
    """
    found = _filename_hint_match(file_path)
    if not found:
        return None
    return found[1] or None  # 空字符串转为 None


def filename_process_options(file_path: str | Path) -> str:
    """返回文件名提示中的原始处理选项字符串

    参数:
        file_path: 文件路径

    返回:
        str: 选项字符串（如 "itF"），无提示返回空字符串
    """
    found = _filename_hint_match(file_path)
    if not found:
        return ""
    return found[2]


def filename_parser_directives(file_path: str | Path) -> tuple[str | None, str]:
    """返回从文件名提示解码的 ``(engine, options)``

    参数:
        file_path: 文件路径

    返回:
        元组：(引擎名或 None, 选项字符串)
    """
    found = _filename_hint_match(file_path)
    if not found:
        return None, ""
    return (found[1] or None), found[2]


def filename_chunk_params(file_path: str | Path) -> dict[str, dict[str, Any]]:
    """返回从文件名提示解码的每选择器分块参数

    把分块选择器字符（F/R/V/P）映射到其规范参数字典；
    提示没有参数或不是可用提示时为空。

    参数:
        file_path: 文件路径

    返回:
        dict: 选择器→参数字典的映射
    """
    found = _filename_hint_match(file_path)
    if not found:
        return {}
    return found[3]


def filename_engine_params(file_path: str | Path) -> dict[str, Any]:
    """返回从文件名提示解码的规范引擎参数

    这些属于提示的引擎标记（如 mineru(page_range=1-3)）；
    提示没有引擎参数或不是可用提示时为空。

    参数:
        file_path: 文件路径

    返回:
        dict: 引擎参数字典
    """
    found = _filename_hint_match(file_path)
    if not found:
        return {}
    return found[4]


def canonicalize_parser_hinted_basename(file_path: str | Path) -> str:
    """返回移除了支持的解析器提示的文件名

    【作用】
    把文件名中的提示部分去掉，只保留原始名称。
    例如 "report.[mineru].pdf" → "report.pdf"。

    只剥离末尾的 ``.[engine].ext``（或 ``.[engine-options].ext`` /
    ``.[-options].ext``）片段，恰好一次，且仅当括号内容是
    识别的提示时。嵌套提示如 ``name.[native].[mineru].pdf``
    因此变为 ``name.[native].pdf``——额外的外层提示不会被解开。

    参数:
        file_path: 文件路径

    返回:
        str: 去除提示后的文件名
    """
    basename = Path(file_path).name  # 取文件名
    found = _filename_hint_match(file_path)  # 查找提示
    if not found:
        return basename  # 无提示，原样返回
    m = found[0]  # 正则匹配对象
    # 拼接提示之前的部分 + 扩展名（跳过提示本身）
    return f"{basename[: m.start()]}{m.group(2)}"


def parser_rules_from_env() -> str:
    """从环境变量读取 LIGHTRAG_PARSER 解析规则字符串

    【说明】LIGHTRAG_PARSER 环境变量存放全局解析规则，
    格式如 "pdf:mineru;docx:native"（按后缀指定引擎）。

    返回:
        str: 规则字符串（去空格），未设置返回空字符串
    """
    return os.getenv("LIGHTRAG_PARSER", "").strip()


def _iter_parser_rule_items(rules: str) -> list[tuple[int, str]]:
    """把规则字符串拆分为单独的规则项列表

    【括号感知切分】';'（首选）或 ','（旧版）在括号深度 0 处
    分隔规则，这样分块参数块内部的逗号（如
    ``R(chunk_ts=800,chunk_ol=80)``）永远不会拆分所在规则。

    参数:
        rules: 规则字符串

    返回:
        list: (序号, 规则项) 元组列表（从 1 开始编号）
    """
    return [
        (index, item.strip())
        for index, item in enumerate(split_top_level(rules, ";,"), start=1)
        if item.strip()  # 跳过空项
    ]


def _rule_pattern_matches_engine_capability(pattern: str, engine: str) -> bool:
    """检查规则的后缀模式是否匹配引擎支持的某个后缀

    参数:
        pattern: 后缀通配模式（如 "pdf" 或 "doc*"）
        engine: 引擎名

    返回:
        bool: 有匹配返回 True
    """
    supported_suffixes = suffix_capabilities(engine)  # 引擎支持的后缀
    # 只要有一个后缀匹配模式即可
    return any(fnmatch.fnmatch(suffix, pattern) for suffix in supported_suffixes)


def _rule_engine_and_options(engine_hint: str) -> tuple[str, str]:
    """拆分 LIGHTRAG_PARSER 规则的右侧（``engine[-options]``）

    返回 ``(normalized_engine, options_str)``。与文件名提示
    拆分器不同，这里总是把第一个 ``-`` 当作引擎/选项边界，
    因为 LIGHTRAG_PARSER 规则不能是纯选项。

    参数:
        engine_hint: 规则右侧字符串（如 "mineru-it"）

    返回:
        元组：(规范引擎名, 选项字符串)
    """
    head, _, tail = engine_hint.partition("-")  # 按第一个 "-" 切分
    return normalize_parser_engine(head), tail.strip()


def validate_parser_routing_config(parser_rules: str | None = None) -> None:
    """验证 LIGHTRAG_PARSER 语法和所需的外部解析器端点

    【作用】
    在服务器启动时检查解析规则配置是否合法，
    发现错误立即抛出异常，避免运行时才发现问题。

    参数:
        parser_rules: 规则字符串，None 则从环境变量读取

    异常:
        ParserRoutingConfigError: 配置无效时抛出
    """
    # 获取规则字符串
    rules = parser_rules_from_env() if parser_rules is None else parser_rules.strip()
    if not rules:
        return  # 没有规则，无需验证

    errors: list[str] = []  # 错误列表
    # 逐条验证规则
    for index, item in _iter_parser_rule_items(rules):
        label = f"rule {index} ({item!r})"
        # 必须包含 ":" 分隔符
        if ":" not in item:
            errors.append(f"{label} must use '<suffix-pattern>:<engine>'")
            continue

        # 拆分后缀模式和引擎提示
        pattern, engine_hint = item.split(":", 1)
        pattern = pattern.strip().lower()
        engine_hint = engine_hint.strip()
        # 剥离参数块
        stripped_hint, engine_param, chunk_param_texts, struct_errors = (
            _extract_param_blocks(engine_hint)
        )
        engine, options_str = _rule_engine_and_options(stripped_hint)

        # 验证后缀模式非空
        if not pattern:
            errors.append(f"{label} has an empty suffix pattern")
            continue
        # 后缀不应含点（用 "pdf" 而非 "*.pdf"）
        if "." in pattern:
            errors.append(
                f"{label} matches suffixes without dots; use 'pdf', not '*.pdf'"
            )
            continue
        # 验证引擎非空
        if not engine_hint:
            errors.append(f"{label} has an empty parser engine")
            continue
        # 验证引擎受支持
        if engine not in supported_parser_engines():
            supported = ", ".join(sorted(supported_parser_engines()))
            errors.append(
                f"{label} uses unsupported parser engine {engine_hint!r}; "
                f"supported engines: {supported}"
            )
            continue
        # 验证模式匹配引擎支持的某个后缀
        if not _rule_pattern_matches_engine_capability(pattern, engine):
            supported_suffixes = ", ".join(sorted(suffix_capabilities(engine)))
            errors.append(
                f"{label} does not match any suffix supported by {engine}; "
                f"supported suffixes: {supported_suffixes}"
            )
        # 验证外部端点已配置
        endpoint_req = parser_engine_endpoint_requirement(engine)
        if endpoint_req and not parser_engine_endpoint_configured(engine):
            errors.append(f"{label} requires {endpoint_req} to be configured")
        # 收集结构错误
        errors.extend(f"{label}: {msg}" for msg in struct_errors)
        # 验证引擎参数
        if engine_param is not None:
            _, e_perrors = parse_engine_params(engine_param, engine=engine, label=label)
            errors.extend(e_perrors)
        # 验证处理选项
        if options_str:
            errors.extend(
                f"{label}: {msg}"
                for msg in validate_process_options(
                    options_str, label="process options"
                )
            )
        # 验证分块参数
        _, param_errors = _parse_chunk_param_texts(chunk_param_texts, label=label)
        errors.extend(param_errors)

    # 有错误则抛出异常
    if errors:
        raise ParserRoutingConfigError(
            "Invalid LIGHTRAG_PARSER configuration: " + "; ".join(errors)
        )


def _matching_rule_directives(
    file_path: str | Path,
    *,
    parser_rules: str | None,
    require_external_endpoint: bool,
) -> tuple[str | None, str, dict[str, dict[str, Any]], dict[str, Any]]:
    """为 file_path 查找第一个匹配的 LIGHTRAG_PARSER 规则

    【作用】
    逐条检查规则，找到第一个后缀匹配且引擎可用的规则，
    返回它指定的引擎、选项和参数。

    返回 ``(engine, options_str, chunk_params, engine_params)``，
    没找到可用规则时 engine 为 None。规则匹配但没有
    ``-options`` 后缀时 options_str 为空；chunk_params 把分块
    选择器字符映射到其规范参数字典；engine_params 是匹配
    规则的引擎标记参数。规则语法在启动时已验证
    （validate_parser_routing_config），所以这里格式错误的
    参数块会尽力跳过而不是抛出异常。

    参数:
        file_path: 文件路径
        parser_rules: 规则字符串
        require_external_endpoint: 是否要求外部端点

    返回:
        元组：(引擎, 选项, 分块参数, 引擎参数)
    """
    suffix = parser_suffix(file_path)  # 取文件后缀
    rules = parser_rules_from_env() if parser_rules is None else parser_rules.strip()
    if not rules:
        return None, "", {}, {}  # 没有规则
    # 逐条检查规则
    for _, item in _iter_parser_rule_items(rules):
        if ":" not in item:
            continue  # 跳过格式错误的规则
        pattern, engine_hint = item.split(":", 1)
        pattern = pattern.strip().lower()
        # 剥离参数块
        stripped_hint, engine_param, chunk_param_texts, _errs = _extract_param_blocks(
            engine_hint.strip()
        )
        engine, options_str = _rule_engine_and_options(stripped_hint)
        # 后缀不匹配模式 → 跳过
        if not fnmatch.fnmatch(suffix, pattern):
            continue
        # 检查引擎是否可用
        if _engine_is_usable(
            engine,
            suffix,
            require_external_endpoint=require_external_endpoint,
        ):
            # 解析分块参数
            chunk_params, _param_errors = _parse_chunk_param_texts(
                chunk_param_texts, label=f"rule {item!r}"
            )
            engine_params: dict[str, Any] = {}
            if engine_param is not None:
                # 解析引擎参数
                engine_params, _e_perrors = parse_engine_params(
                    engine_param, engine=engine, label=f"rule {item!r}"
                )
            return engine, options_str, chunk_params, engine_params
    return None, "", {}, {}  # 没有匹配的规则


@dataclass(frozen=True)
class ParserDirectives:
    """完全解析后的每文件解析指令

    【作用】
    把一个文件的所有解析决策打包成一个不可变对象：
    用哪个引擎、什么处理选项、分块参数、引擎参数。

    process_options 保持纯选择器字符串（i/t/e/!/F/R/V/P）；
    参数存放在独立字段。chunk_params 把分块选择器字符映射到
    其规范参数字典，送入现有的 chunk_options 通道。
    engine_params 是解析引擎的扁平规范参数字典（如 MinerU 的
    page_range / language / local_parse_method，Docling 的 force_ocr）；
    它被编码到持久化的 parse_engine 字段，由外部解析器在
    解析时消费。

    【frozen=True】创建后不可修改，保证解析结果不被意外篡改。
    """

    engine: str                              # 选定的解析引擎
    process_options: str                     # 处理选项字符串
    chunk_params: dict[str, dict[str, Any]]  # 分块选择器→参数字典
    engine_params: dict[str, Any]            # 引擎参数字典


def resolve_parser_directives(
    file_path: str | Path,
    *,
    parser_rules: str | None = None,
    require_external_endpoint: bool = True,
) -> ParserDirectives:
    """为文件解析引擎、处理选项和每文件参数

    【作用】
    这是解析路由的"总决策函数"，综合文件名提示、全局规则、
    默认值三个来源，决定一个文件最终怎么解析。

    【解析优先级】（与 resolve_file_parser_engine 一致）：
        1. 文件名 ``[hint]`` —— 引擎和/或选项优先。
        2. ``LIGHTRAG_PARSER`` 规则 —— 第一个匹配的规则为
           文件名提示未指定的引擎/选项提供默认值。
        3. 默认引擎 ``legacy``，选项为空。

    选择器（i/t/e/!/FRVP）保持旧版"文件名选项整体覆盖规则
    选项"的行为。分块参数按选择器字符覆盖：规则参数在先，
    然后文件名提示参数（共享键时文件名获胜）。

    参数:
        file_path: 文件路径
        parser_rules: 规则字符串
        require_external_endpoint: 是否要求外部端点

    返回:
        ParserDirectives: 完全解析后的解析指令
    """
    suffix = parser_suffix(file_path)  # 取文件后缀
    # 严格验证文件名提示（无效则抛异常）
    _validate_filename_hint_for_resolution(
        file_path,
        require_external_endpoint=require_external_endpoint,
    )

    # 提取文件名提示的引擎、选项、参数
    hinted_engine, hinted_options = filename_parser_directives(file_path)
    hinted_chunk_params = filename_chunk_params(file_path)
    hinted_engine_params = filename_engine_params(file_path)
    # 文件名提示参数所属的引擎（在下面可用性清空之前捕获）；
    # 如果这个引擎没有赢得解析，引擎参数会被丢弃。注：在严格
    # 验证下清空实际上不可达（验证器会先抛异常），所以当提示
    # 引擎存在时，这通常等于解析出的引擎。
    hinted_engine_for_params = hinted_engine
    if hinted_engine and not _engine_is_usable(
        hinted_engine, suffix, require_external_endpoint=require_external_endpoint
    ):
        # 提示引擎无法处理这个文件（如后缀错误或端点缺失）；
        # 回退到基于规则的解析，但保留提示选项（如果有）。
        hinted_engine = None

    # 查找匹配的规则指令
    rule_engine, rule_options, rule_chunk_params, rule_engine_params = (
        _matching_rule_directives(
            file_path,
            parser_rules=parser_rules,
            require_external_endpoint=require_external_endpoint,
        )
    )

    # 按后缀的默认引擎
    default_engine = _DEFAULT_ENGINE_BY_SUFFIX.get(suffix)
    if default_engine and not _engine_is_usable(
        default_engine, suffix, require_external_endpoint=require_external_endpoint
    ):
        default_engine = None

    # 【核心决策】按优先级选择引擎：提示 > 规则 > 默认 > legacy
    engine = hinted_engine or rule_engine or default_engine or PARSER_ENGINE_LEGACY
    # 选项：提示优先，否则用规则的
    options_str = hinted_options or rule_options

    # 按选择器字符覆盖分块参数：规则在先，文件名提示获胜。
    chunk_params: dict[str, dict[str, Any]] = {}
    for selector in set(rule_chunk_params) | set(hinted_chunk_params):
        merged = {
            **rule_chunk_params.get(selector, {}),      # 规则参数打底
            **hinted_chunk_params.get(selector, {}),    # 提示参数覆盖
        }
        if merged:
            chunk_params[selector] = merged

    # 引擎参数是扁平的（每文件一个解析引擎）。只保留所属引擎
    # == 解析引擎的参数：规则参数在先，然后文件名提示参数
    # （共享键时文件名获胜）。属于落选引擎的参数被丢弃。
    engine_params: dict[str, Any] = {}
    if rule_engine == engine:
        engine_params.update(rule_engine_params)
    if hinted_engine_for_params == engine:
        engine_params.update(hinted_engine_params)

    # 打包成不可变的指令对象返回
    return ParserDirectives(
        engine=engine,
        process_options=sanitize_process_options(options_str),
        chunk_params=chunk_params,
        engine_params=engine_params,
    )


def resolve_file_parser_engine(
    file_path: str | Path,
    *,
    parser_rules: str | None = None,
    require_external_endpoint: bool = True,
) -> str:
    """在内容提取前解析源文件的提取引擎

    【作用】
    只关心用哪个引擎（不关心选项/参数）时的便捷入口。

    参数:
        file_path: 文件路径
        parser_rules: 规则字符串
        require_external_endpoint: 是否要求外部端点

    返回:
        str: 解析引擎名
    """
    engine, _ = resolve_file_parser_directives(
        file_path,
        parser_rules=parser_rules,
        require_external_endpoint=require_external_endpoint,
    )
    return engine


def resolve_file_parser_directives(
    file_path: str | Path,
    *,
    parser_rules: str | None = None,
    require_external_endpoint: bool = True,
) -> tuple[str, str]:
    """在提取前解析源文件的 ``(engine, process_options)``

    【作用】
    这是 resolve_parser_directives 的向后兼容薄包装；
    还需要每文件分块/引擎参数的调用方应该直接使用
    resolve_parser_directives。

    参数:
        file_path: 文件路径
        parser_rules: 规则字符串
        require_external_endpoint: 是否要求外部端点

    返回:
        元组：(引擎名, 处理选项字符串)
    """
    directives = resolve_parser_directives(
        file_path,
        parser_rules=parser_rules,
        require_external_endpoint=require_external_endpoint,
    )
    return directives.engine, directives.process_options


def resolve_stored_document_parser_engine(
    file_path: str | Path,
    content_data: dict[str, Any] | None,
) -> str:
    """在处理期间为 full_docs 行解析解析器引擎键

    【作用】
    文档处理时（尤其是恢复/重试场景），根据已存储的文档
    格式决定用哪个引擎。返回注册表键：无操作格式用内部的
    reuse/passthrough 处理器，pending_parse 用真实引擎名。
    从不抛异常也从不过滤未知的存储引擎——解析 worker
    决定回退/验证（这样它的警告路径才会真正触发）。

    参数:
        file_path: 文件路径
        content_data: 存储的文档内容数据

    返回:
        str: 解析器引擎键
    """
    if content_data:
        # 读取文档格式（默认 RAW）
        doc_format = content_data.get("parse_format", FULL_DOCS_FORMAT_RAW)
        # 所有 lightrag 格式的行复用已解析的 sidecar（sidecar 可选；
        # ReuseParser 能容忍缺失）。在恢复/重试时到达这里。
        if doc_format == FULL_DOCS_FORMAT_LIGHTRAG:
            return PARSER_ENGINE_REUSE
        # 任何非 pending 的都是已提取内容（raw 直接插入或
        # legacy 提取的 RAW）→ 原样透传。
        if doc_format != FULL_DOCS_FORMAT_PENDING_PARSE:
            return PARSER_ENGINE_PASSTHROUGH
        # PENDING_PARSE：原样尊重存储的引擎；只有缺失时才
        # 回退到文件名规则。
        pending_engine = normalize_parser_engine(content_data.get("parse_engine"))
        if pending_engine:
            return pending_engine

    # 其他情况回退到基于文件名的引擎解析
    return resolve_file_parser_engine(file_path)
