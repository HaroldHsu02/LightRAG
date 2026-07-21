"""
constants.py - LightRAG 集中配置常量模块

【文件作用】
本文件集中定义了 LightRAG 系统中使用的所有默认配置常量。
将这些值集中管理可以确保一致性，并使维护更加容易。

【什么是常量？】
常量是程序中不会改变的值（通常用全大写字母命名）。
例如：DEFAULT_TOP_K = 40 表示默认检索前 40 个最相关的结果。
将常量集中定义在一个文件中，方便统一修改和管理。

【常量分类】
1. 服务器设置（工作进程数、最大图节点数）
2. 提取设置（摘要语言、实体名称长度限制）
3. 查询和检索配置（top_k、token 限制、相似度阈值）
4. 分块器配置（分隔符、句子分割正则）
5. 文档管道配置（解析引擎、并发数）
6. LLM 优先级配置（查询/摘要/处理的优先级）
7. 多模态分析配置（图像最小尺寸、描述最小 token）
8. 嵌入配置（批处理大小、异步数）
9. 日志配置（文件大小、备份数）
"""

# 导入类型提示工具：
# - Literal: 限定值只能是几个特定的字面量（如 Literal["F", "R"] 只能是 "F" 或 "R"）
# - TypeAlias: 用于创建类型别名（给复杂类型起一个简短的名字）
from typing import Literal, TypeAlias

# ==================== 服务器设置默认值 ====================

DEFAULT_WOKERS = 2  # 默认工作进程数（Gunicorn 多进程部署时的进程数量）
DEFAULT_MAX_GRAPH_NODES = 1000  # 前端图谱可视化最大节点数（防止浏览器卡顿）

# ==================== 实体/关系提取设置默认值 ====================

DEFAULT_SUMMARY_LANGUAGE = "English"  # 默认摘要语言（LLM 生成描述时使用的语言）
DEFAULT_MAX_GLEANING = 1  # 最大"拾遗"轮数（LLM 提取不完整时追加提取的次数）
DEFAULT_ENTITY_NAME_MAX_LENGTH = 256  # 实体名称最大字符数（超过会被截断）
# 实体名称最大 UTF-8 字节数限制
# 【为什么需要字节限制？】
# Milvus 向量数据库按字节（而非字符）计算 VARCHAR 字段长度。
# 中文字符在 UTF-8 编码中占 3 个字节，所以一个 256 字符的中文名可能超过 512 字节。
# 此值必须 <= milvus_impl.py 中 entity_name/src_id/tgt_id 字段的 max_length。
DEFAULT_ENTITY_NAME_MAX_BYTES = 512

# ==================== 每次 LLM 响应的输出限制 ====================

DEFAULT_MAX_EXTRACTION_RECORDS = 100  # 单次提取最大记录数（实体+关系总数上限）
DEFAULT_MAX_EXTRACTION_ENTITIES = 40  # 单次提取最大实体数

# ==================== 描述摘要配置 ====================
# 【什么是描述摘要？】
# 同一个实体可能在多个文档中被提到，每次都有不同的描述。
# 当描述片段积累到一定数量时，用 LLM 将它们合并为一段简洁的摘要。

# 触发 LLM 摘要的描述片段数量阈值（达到 8 个片段时触发合并摘要）
DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE = 8
# 触发 LLM 摘要的最大描述 token 数（描述总长度超过此值时触发摘要）
DEFAULT_SUMMARY_MAX_TOKENS = 1200
# LLM 摘要输出的推荐长度（token 数）
DEFAULT_SUMMARY_LENGTH_RECOMMENDED = 600
# 发送给 LLM 进行摘要的最大上下文 token 数
DEFAULT_SUMMARY_CONTEXT_SIZE = 12000
# 实体提取输入的最大 token 数（发送给 LLM 的文本块最大长度）
DEFAULT_MAX_EXTRACT_INPUT_TOKENS = 20480
# 章节上下文面包屑的最大 token 数
# 【什么是章节上下文？】
# 当文档有层级标题时（如 "第1章 > 1.1节"），这个路径帮助 LLM 理解文本块的位置。
# 超过此预算时，面包屑会折叠为 "首级 → … → 末级" 的简短形式。
DEFAULT_MAX_SECTION_CONTEXT_TOKENS = 256
# 面包屑中每个标题的最大字符数
# 必须小于 MAX_SECTION_CONTEXT_TOKENS 的 1/3，确保折叠后的两级形式不超预算
DEFAULT_HEADING_LEVEL_MAX_CHARS = 80
# 图字段分隔符 - 用于分隔描述、来源ID和关系键等多个值
# 【重要】数据一旦插入后，此分隔符不可更改！
GRAPH_FIELD_SEP = "<SEP>"

# ==================== 查询和检索配置默认值 ====================
# 【什么是 top_k？】
# top_k 表示检索时返回前 k 个最相关的结果。
# 例如 top_k=40 表示从知识图谱中找出最相关的 40 个实体/关系。

DEFAULT_TOP_K = 40  # 知识图谱检索的默认 top_k（返回最相关的 40 个实体/关系）
DEFAULT_CHUNK_TOP_K = 20  # 文本块检索的默认 top_k（返回最相关的 20 个文本块）
DEFAULT_MAX_ENTITY_TOKENS = 6000  # 实体上下文最大 token 数（发送给 LLM 的实体信息上限）
DEFAULT_MAX_RELATION_TOKENS = 8000  # 关系上下文最大 token 数（发送给 LLM 的关系信息上限）
DEFAULT_MAX_TOTAL_TOKENS = 30000  # 总上下文最大 token 数（所有检索内容的总上限）
DEFAULT_COSINE_THRESHOLD = 0.2  # 余弦相似度阈值（低于此值的结果会被过滤掉）
DEFAULT_RELATED_CHUNK_NUMBER = 5  # 每个实体/关系关联的默认文本块数量
DEFAULT_KG_CHUNK_PICK_METHOD = "VECTOR"  # 知识图谱文本块选择方法（VECTOR=向量相似度，WEIGHT=权重轮询）

# ==================== 重排序配置默认值 ====================
# 【什么是重排序（Rerank）？】
# 重排序是在初步检索后，用更精确的模型对结果重新排序。
# 类似于搜索引擎：先快速找到候选结果，再用更精确的算法排序。

DEFAULT_MIN_RERANK_SCORE = 0.0  # 最低重排序分数（低于此分数的结果会被丢弃）
DEFAULT_RERANK_BINDING = "null"  # 重排序服务绑定（"null" 表示不启用重排序）

# ==================== 来源 ID 限制配置 ====================
# 【什么是来源 ID？】
# 每个实体/关系可能来自多个文本块，来源 ID 记录了它来自哪些文本块。
# 为了防止数据过大，需要限制每个实体/关系保存的来源 ID 数量。

DEFAULT_MAX_SOURCE_IDS_PER_ENTITY = 200  # 每个实体最大来源 ID 数
DEFAULT_MAX_SOURCE_IDS_PER_RELATION = 200  # 每个关系最大来源 ID 数
# 来源 ID 限制方法：
# - KEEP: 保留最早的（合并操作少，速度快）
# - FIFO: 先进先出（删除最早的，保留最新的）
SOURCE_IDS_LIMIT_METHOD_KEEP = "KEEP"  # 保留最早的来源 ID
SOURCE_IDS_LIMIT_METHOD_FIFO = "FIFO"  # 先进先出（删除最早的）
DEFAULT_SOURCE_IDS_LIMIT_METHOD = SOURCE_IDS_LIMIT_METHOD_KEEP  # 默认使用 KEEP 方法
VALID_SOURCE_IDS_LIMIT_METHODS = {  # 有效的限制方法集合（用于验证用户输入）
    SOURCE_IDS_LIMIT_METHOD_KEEP,
    SOURCE_IDS_LIMIT_METHOD_FIFO,
}
# 每个实体/关系保存的最大文件路径数（仅用于显示，不影响查询性能）
DEFAULT_MAX_FILE_PATHS = 75

# Milvus 中 file_path 字段的长度限制（不应更改）
# file_path 必须存储所有文件路径（最多 DEFAULT_MAX_FILE_PATHS 个）
DEFAULT_MAX_FILE_PATH_LENGTH = 32768
# 文件路径被截断时的占位符文本（表示还有更多文件路径未显示）
DEFAULT_FILE_PATH_MORE_PLACEHOLDER = "truncated"

# ==================== LLM 温度配置 ====================
# 【什么是温度（Temperature）？】
# 温度控制 LLM 输出的随机性：
# - 温度低（0.0-0.3）：输出更确定、更保守，适合事实性任务
# - 温度高（0.7-1.0）：输出更多样、更有创意，适合创意写作
DEFAULT_TEMPERATURE = 1.0  # 默认 LLM 温度值

# ==================== 异步配置默认值 ====================
# 【什么是异步并发？】
# 异步并发允许同时发送多个网络请求（如同时向 LLM 发送多个提取请求），
# 而不是一个一个等待。但并发数不能太大，否则会被 API 限流。

DEFAULT_MAX_ASYNC = 4  # 默认最大异步并发数（同时发送的 LLM 请求数）
DEFAULT_MAX_PARALLEL_INSERT = 3  # 默认最大并行插入数（同时处理的文档数）

# ==================== 分块器默认配置 ====================
# 【什么是分块（Chunking）？】
# 分块是将长文档切分成小块的过程。
# 因为 LLM 有上下文窗口限制，不能一次处理整篇文档，
# 所以需要先将文档切分成合适大小的小块，然后逐块提取知识。
#
# 以下分隔符支持国际化（i18n），确保中文/混合语言文档能正确分割。
# 可通过环境变量 CHUNK_R_SEPARATORS / CHUNK_V_SENTENCE_SPLIT_REGEX 覆盖。
#
# DEFAULT_R_SEPARATORS: 递归字符分块器尝试的分隔符级联。
# 顺序很重要——最强的边界在前：
# 段落(\n\n) > 行(\n) > 中文句末(。！？) > 中文分句(；，) > 空格 > 字符
# 英文句末标点(.?!)故意不包含，因为递归分割器是字面字符串匹配，
# "." 会错误地分割数字(0.95)和缩写(e.g.)。
DEFAULT_R_SEPARATORS: tuple[str, ...] = (
    "\n\n",   # 段落分隔符（两个换行 = 新段落）
    "\n",     # 行分隔符（一个换行 = 新行）
    "。",     # 中文句号（句子结束）
    "！",     # 中文叹号
    "？",     # 中文问号
    "；",     # 中文分号（半句结束）
    "，",     # 中文逗号（子句结束）
    " ",      # 空格（英文单词边界）
    "",       # 空字符串（最后手段：按单个字符分割）
)
# 句子分割正则表达式 - 用于语义分块器（SemanticChunker）
# 【什么是正则表达式？】
# 正则表达式是一种文本模式匹配工具，用特殊符号描述“什么样的文本”。
# 这里定义了两个分支：
# - (?<=[.?!])\s+ : 英文句子结束后跟空格（避免分割 0.95 这样的数字）
# - (?<=[。？！]) : 中文句末标点后直接分割（中文没有句间空格）
DEFAULT_SENTENCE_SPLIT_REGEX = r"(?<=[.?!])\s+|(?<=[。？！])"

# 段落语义分块器的默认目标大小
# 【为什么比全局 CHUNK_SIZE 大？】
# 段落语义分块需要更多余量来保持语义相关段落的完整性，
# 如果用较小的 CHUNK_SIZE(1200) 会强制过早分割，违背了该策略的目的。
DEFAULT_CHUNK_P_SIZE = 2000

# ==================== 段落语义分块 - 参考文献检测配置 ====================
# 【什么是“丢弃参考文献”？】
# 学术论文末尾的“参考文献”列表通常不包含有用知识，
# 启用此选项可以在分块时自动跳过参考文献部分。

# 参考文献块只在文档最后 N 个内容块内才被丢弃（安全窗口，防止误删文档中间的“参考文献”小节）
DEFAULT_P_REFERENCES_TAIL_N = 2
# 标识参考文献章节的标题前缀（英文不区分大小写匹配，中文“参考文献”作为纯前缀匹配）
DEFAULT_P_REFERENCES_HEADINGS = ("References", "Bibliography", "参考文献")

# ==================== LightRAG 文档管道配置 ====================
# 【什么是文档管道？】
# 文档管道是文档从"上传"到"变成知识图谱"的完整处理流程：
# 上传 → 解析 → 分块 → 提取实体/关系 → 存入知识图谱

FULL_DOCS_FORMAT_RAW = "raw"  # 原始格式：内容直接存储在 full_docs["content"] 中
# 解析后持久化标记：解析器写入的 full_docs 行携带此格式标记；
# 恢复/重试时路由到 ReuseParser。不是有效的入队 docs_format。
FULL_DOCS_FORMAT_LIGHTRAG = "lightrag"  # LightRAG 文档格式：内容存储在 LightRAG Document 文件中
FULL_DOCS_FORMAT_PENDING_PARSE = (
    "pending_parse"  # 待解析格式：文件已保存但尚未解析，parse_native 会从磁盘读取
)
# LightRAG 文档内容前缀标记
# 当 format=lightrag 时，content 以 "{{LRdoc}}" 开头 + 解析文档的摘要预览，
# 这样分页 API 可以显示真实预览而无需加载完整的 LightRAG Document 文件。
LIGHTRAG_DOC_CONTENT_PREFIX = "{{LRdoc}}"
# ==================== 解析引擎标识符 ====================
# 【什么是解析引擎？】
# 解析引擎负责将不同格式的文件（PDF、Word、Markdown 等）转换为纯文本。
# LightRAG 支持多种解析引擎，每种有不同的优势和适用场景。
# 用户可选择的引擎及其后缀能力定义在 lightrag.parser.registry 中。

PARSER_ENGINE_LEGACY = "legacy"    # 传统引擎（简单的文本提取）
PARSER_ENGINE_NATIVE = "native"    # 原生引擎（内置解析器，支持 DOCX 等）
PARSER_ENGINE_MINERU = "mineru"    # MinerU 引擎（外部 HTTP 服务，适合 PDF）
PARSER_ENGINE_DOCLING = "docling"  # Docling 引擎（外部 HTTP 服务，IBM 开源）
PARSED_DIR_NAME = "__parsed__"     # 解析结果存放目录名
# 文件提取错误摘要的前缀标记
# 当文档解析失败时，用此前缀生成一个临时摘要，
# 后续失败可以替换旧的生成摘要，但不会覆盖真实的原始文档摘要。
FILE_EXTRACTION_SUMMARY_PREFIX = "[File Extraction]"

# ==================== 解析产物子目录后缀 ====================
# 解析后的文件存放在 <input>/__parsed__/ 目录下，
# 不同引擎的产物用不同后缀区分。
# 新增引擎时应将其原始目录后缀添加到 PARSED_ARTIFACT_DIR_SUFFIXES，
# 这样删除操作会自动清理它们。

PARSED_DIR_SUFFIX = ".parsed"           # 解析规格 sidecar 布局（所有引擎通用）
MINERU_RAW_DIR_SUFFIX = ".mineru_raw"   # MinerU 原始束保存目录
DOCLING_RAW_DIR_SUFFIX = ".docling_raw" # Docling 原始束保存目录
NATIVE_RAW_DIR_SUFFIX = ".native_raw"   # 原生解析器下载图片缓存目录
PARSED_ARTIFACT_DIR_SUFFIXES: tuple[str, ...] = (  # 所有解析产物目录后缀集合
    PARSED_DIR_SUFFIX,
    MINERU_RAW_DIR_SUFFIX,
    DOCLING_RAW_DIR_SUFFIX,
    NATIVE_RAW_DIR_SUFFIX,
)

# ==================== 每文件处理选项 ====================
# 【什么是处理选项？】
# 处理选项通过文件名提示或 LIGHTRAG_PARSER 规则指定，
# 控制每个文件的处理方式（如是否分析图片、是否跳过知识图谱构建等）。
# 详见 docs/FileProcessingConfiguration-zh.md

PROCESS_OPTION_IMAGES = "i"    # 启用 VLM 分析图片/图表（VLM = 视觉语言模型）
PROCESS_OPTION_TABLES = "t"    # 启用 VLM 分析表格
PROCESS_OPTION_EQUATIONS = "e" # 启用 VLM 分析数学公式
PROCESS_OPTION_SKIP_KG = "!"   # 跳过实体/关系提取（不构建知识图谱，仅存储文本块）
# 分块策略选项类型别名（只能是 "F"、"R"、"V"、"P" 四种之一）
ProcessChunkingOption: TypeAlias = Literal["F", "R", "V", "P"]
PROCESS_OPTION_CHUNK_FIXED: ProcessChunkingOption = (
    "F"  # 固定长度分块（默认）- 按固定 token 数切分
)
PROCESS_OPTION_CHUNK_RECURSIVE: ProcessChunkingOption = (
    "R"  # 递归语义分块 - 按分隔符层级递归切分
)
PROCESS_OPTION_CHUNK_VECTOR: ProcessChunkingOption = (
    "V"  # 向量驱动语义分块 - 用嵌入向量检测语义边界
)
PROCESS_OPTION_CHUNK_PARAGRAH: ProcessChunkingOption = (
    "P"  # 段落驱动语义分块 - 按段落和标题结构切分
)

# 所有分块策略字符的冻结集合（用于快速判断某个字符是否是分块策略）
PROCESS_OPTION_CHUNK_CHARS: frozenset[ProcessChunkingOption] = frozenset(
    {
        PROCESS_OPTION_CHUNK_FIXED,
        PROCESS_OPTION_CHUNK_RECURSIVE,
        PROCESS_OPTION_CHUNK_VECTOR,
        PROCESS_OPTION_CHUNK_PARAGRAH,
    }
)
# 所有支持的处理选项的冻结集合（用于验证用户输入是否合法）
SUPPORTED_PROCESS_OPTIONS = frozenset(
    {
        PROCESS_OPTION_IMAGES,
        PROCESS_OPTION_TABLES,
        PROCESS_OPTION_EQUATIONS,
        PROCESS_OPTION_SKIP_KG,
        PROCESS_OPTION_CHUNK_FIXED,
        PROCESS_OPTION_CHUNK_RECURSIVE,
        PROCESS_OPTION_CHUNK_VECTOR,
        PROCESS_OPTION_CHUNK_PARAGRAH,
    }
)

# ==================== 并发配置 ====================

DEFAULT_MAX_PARALLEL_ANALYZE = 5  # 多模态分析（VLM）最大并发数

# 每个解析引擎的最大并发数
# mineru/docling 是资源密集型（GPU/CPU + 内存），所以默认并发数较小(2)；
# 资源紧张时可降为 1，资源充裕时可通过 MAX_PARALLEL_PARSE_* 环境变量提高。
DEFAULT_MAX_PARALLEL_PARSE_NATIVE = 5   # 原生解析器最大并发数
DEFAULT_MAX_PARALLEL_PARSE_MINERU = 2   # MinerU 解析器最大并发数
DEFAULT_MAX_PARALLEL_PARSE_DOCLING = 2  # Docling 解析器最大并发数

# ==================== 分阶段管道队列大小 ====================
# 【什么是队列？】
# 队列是一种"先入先出"的数据结构，就像排队一样。
# 文档处理管道分为多个阶段，每个阶段有自己的队列：
DEFAULT_QUEUE_SIZE_PARSE = 20    # 解析队列大小（等待解析的文档数）
DEFAULT_QUEUE_SIZE_ANALYZE = 100 # 分析队列大小（等待 VLM 分析的项数）
DEFAULT_QUEUE_SIZE_INSERT = 4    # 插入队列大小（等待写入知识图谱的文档数）

# ==================== LLM/嵌入调用优先级配置 ====================
# 【什么是优先级队列？】
# 优先级队列是一种特殊的队列，不是"先入先出"，而是"优先级高的先执行"。
# 数值越小优先级越高（类似 asyncio.PriorityQueue）。
# 优先级只在同一个角色队列内排序（extract/keyword/query/vlm）。

# 查询阶段优先级（最高）- 用户交互式查询/关键词 LLM 调用和查询时嵌入
# 用户查询需要快速响应，所以给最高优先级
DEFAULT_QUERY_PRIORITY = 5
# 摘要生成优先级 - 实体/关系描述摘要，优先于原始提取但低于交互查询
DEFAULT_SUMMARY_PRIORITY = 8
# 处理阶段优先级 - 实体/关系提取（文档摄入），也是未指定优先级时的默认值
DEFAULT_PROCESSING_PRIORITY = 10
# 多模态分析优先级 - 与处理阶段相同，确保分析和摄入公平共享队列
DEFAULT_MM_ANALYSIS_PRIORITY = DEFAULT_PROCESSING_PRIORITY

# ==================== 多模态分析/分块阈值 ====================
# 【什么是多模态分析？】
# 多模态分析是用视觉语言模型（VLM）分析文档中的图片、表格、公式等
# 非文本内容，将它们转换为文字描述，然后参与知识图谱构建。

# 多模态文本块描述的最小 token 数
# 截断描述以适配 MAX_EXTRACT_INPUT_TOKENS 时，不能低于此值，
# 否则描述太短无法支撑有用的实体提取，管道会报错而非生成空壳。
DEFAULT_MM_CHUNK_DESCRIPTION_MIN_TOKENS = 100
# VLM 分析接受的最小图像边长（像素）
# 宽或高小于此值的图片被视为装饰性元素（图标、分隔线等），跳过分析。
DEFAULT_MM_IMAGE_MIN_PIXEL = 64

# ==================== 嵌入配置默认值 ====================
# 【什么是嵌入（Embedding）？】
# 嵌入是将文本转换为数值向量的过程。
# 转换后，语义相似的文本在向量空间中距离更近，
# 这样就能通过计算向量距离来找到最相关的内容。

DEFAULT_EMBEDDING_FUNC_MAX_ASYNC = 8  # 嵌入函数最大异步并发数
DEFAULT_EMBEDDING_BATCH_NUM = 10      # 嵌入计算默认批处理大小（每次发送 10 条文本）

# ==================== 超时配置 ====================

DEFAULT_TIMEOUT = 300          # Gunicorn 工作进程超时（秒）
DEFAULT_LLM_TIMEOUT = 240      # LLM 调用默认超时（秒）- LLM 生成可能很慢
DEFAULT_EMBEDDING_TIMEOUT = 30  # 嵌入调用默认超时（秒）- 嵌入计算通常很快

# ==================== 重排序异步/超时配置 ====================
# 重排序调用通常比完整 LLM 生成快得多，所以有自己的超时默认值。
DEFAULT_RERANK_MAX_ASYNC = DEFAULT_MAX_ASYNC  # 重排序最大并发数（回退到基础 MAX_ASYNC）
DEFAULT_RERANK_TIMEOUT = 30                   # 重排序超时（秒）

# ==================== 跨工作进程全局并发控制 ====================
# 【什么是多工作进程？】
# Gunicorn 可以启动多个工作进程（worker）同时处理请求。
# 全局并发控制确保所有 worker 加起来不会同时发送太多 LLM 请求。
# 通过"租约"机制实现：每个 worker 获取槽位后定期发心跳，
# 心跳超时的租约会被其他 worker 回收。

DEFAULT_GLOBAL_SLOT_HEARTBEAT_TTL = 20.0  # 心跳生存时间（秒）- 约为健康检查间隔的 4 倍
DEFAULT_GLOBAL_SLOT_SUSPECT_GRACE = 20.0  # 可疑租约的额外宽限期（秒）
# 工作进程等待空闲槽位时的轮询退避边界
# 等待最久的进程以最小间隔轮询（软 FIFO），其他等待者指数退避。
DEFAULT_GLOBAL_SLOT_POLL_MIN = 0.05        # 最小轮询间隔（秒）
DEFAULT_GLOBAL_SLOT_POLL_DEFERRED_MAX = 0.4  # 最大延迟轮询间隔（秒）
# 等待者记录在此 TTL 内未刷新则被忽略和清除（防止崩溃的进程占用位置）
DEFAULT_GLOBAL_SLOT_WAITER_STALE_TTL = 1.0
# 工作进程持有全局槽位时最多连续处理的僵尸队列条目数
DEFAULT_GLOBAL_SLOT_DRAIN_LIMIT = 16
# 物理队列压缩（仅全局限制模式）：僵尸数超过阈值时触发
DEFAULT_ZOMBIE_COMPACT_THRESHOLD = 64   # 触发压缩的僵尸数阈值
DEFAULT_COMPACT_BATCH_LIMIT = 512       # 每次维护处理的最大批次
# 跨工作进程队列统计：超过此 TTL 的快照会被清除
DEFAULT_QUEUE_STATS_STALE_TTL = 15.0
DEFAULT_QUEUE_STATS_MIN_PUBLISH_INTERVAL = 0.1  # 统计发布最小间隔（防抖）

# ==================== 日志配置默认值 ====================
# 【什么是日志？】
# 日志是程序运行时自动记录的"日记"，用于调试和监控。
# 日志文件会按大小自动轮转（旧日志被压缩备份）。

DEFAULT_LOG_MAX_BYTES = 10485760  # 单个日志文件最大字节数（默认 10MB）
DEFAULT_LOG_BACKUP_COUNT = 5      # 保留的日志备份数（默认 5 个）
DEFAULT_LOG_FILENAME = "lightrag.log"  # 默认日志文件名

# ==================== Ollama 服务器配置默认值 ====================
# 【什么是 Ollama？】
# Ollama 是一个本地运行大语言模型的工具。
# LightRAG 提供 Ollama 兼容 API，让其他工具可以像调用 Ollama 一样调用 LightRAG。
# 以下是模拟 Ollama 模型信息的默认值。

DEFAULT_OLLAMA_MODEL_NAME = "lightrag"          # 模型名称
DEFAULT_OLLAMA_MODEL_TAG = "latest"             # 模型标签
DEFAULT_OLLAMA_MODEL_SIZE = 7365960935          # 模型大小（字节，约 7GB）
DEFAULT_OLLAMA_CREATED_AT = "2024-01-15T00:00:00Z"  # 创建时间
DEFAULT_OLLAMA_DIGEST = "sha256:lightrag"       # 模型摘要（哈希值）
