"""NVIDIA NIM 嵌入服务接口

【文件作用】
本文件提供 NVIDIA NIM（NVIDIA Inference Microservices）的嵌入功能。
NVIDIA 提供了专门用于文本嵌入的 API 服务，
本模块通过 OpenAI 兼容接口调用 NVIDIA 的嵌入模型。

【什么是 NVIDIA NIM？】
NVIDIA NIM 是 NVIDIA 提供的 AI 模型推理服务平台，
托管了各种预训练模型，包括文本嵌入模型。
它使用与 OpenAI 相同的 API 格式，只是 base_url 不同。

【核心函数】
- nvidia_openai_embed(): 将文本转换为向量（嵌入）

【使用场景】
当用户有 NVIDIA API 密钥时，可以使用 NVIDIA 的嵌入模型
将文本转换为 2048 维的向量表示。
"""

import sys  # 系统模块，用于检查 Python 版本
import os   # 操作系统接口，用于设置环境变量

# Python 版本检查（当前版本无特殊处理，保留扩展位）
if sys.version_info < (3, 9):
    pass
else:
    pass

# pipmaster: 动态安装依赖库的工具
# 如果用户没有安装 openai 库，自动帮用户安装
import pipmaster as pm  # 动态库安装管理器

# 检查 openai 库是否已安装，未安装则自动安装
if not pm.is_installed("openai"):
    pm.install("openai")

# 从 openai 库导入所需组件
from openai import (
    AsyncOpenAI,          # 异步 OpenAI 客户端（NVIDIA 兼容 OpenAI 接口）
    APIConnectionError,   # API 连接错误（网络不通）
    RateLimitError,       # 速率限制错误（调用太频繁）
    APITimeoutError,      # API 超时错误（响应太慢）
)
# tenacity: 自动重试库，当 API 调用失败时自动重试
from tenacity import (
    retry,                      # 重试装饰器
    stop_after_attempt,         # 停止条件：最多尝试 N 次
    wait_exponential,           # 等待策略：指数退避（4s, 8s, 16s...）
    retry_if_exception_type,    # 只对特定异常类型重试
)

# 导入 LightRAG 的嵌入函数包装器
from lightrag.utils import (
    wrap_embedding_func_with_attrs,  # 为嵌入函数附加元数据（维度、最大token等）
)


import numpy as np  # 数值计算库，用于处理向量数组


# ==================== NVIDIA 嵌入函数 ====================
# @wrap_embedding_func_with_attrs: 附加嵌入模型的元数据
#   - embedding_dim=2048: 输出向量维度为 2048
#   - max_token_size=8192: 单次最多处理 8192 个 token
#   - model_name: 模型标识名
@wrap_embedding_func_with_attrs(
    embedding_dim=2048, max_token_size=8192, model_name="nvidia_embedding_model"
)
# @retry: 自动重试配置
#   - 最多重试 3 次
#   - 等待时间指数增长（4秒→8秒→16秒，最大60秒）
#   - 只对网络/速率/超时错误重试（参数错误不重试）
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_exception_type(
        (RateLimitError, APIConnectionError, APITimeoutError)
    ),
)
async def nvidia_openai_embed(
    texts: list[str],  # 要嵌入的文本列表
    model: str = "nvidia/llama-3.2-nv-embedqa-1b-v1",  # NVIDIA 嵌入模型名
    # NVIDIA NIM API 地址（与 OpenAI 格式兼容）
    base_url: str = "https://integrate.api.nvidia.com/v1",
    api_key: str = None,  # NVIDIA API 密钥
    input_type: str = "passage",  # 输入类型："passage"用于文档嵌入，"query"用于查询嵌入
    trunc: str = "NONE",  # 截断策略：NONE=不截断, START=截开头, END=截结尾
    encode: str = "float",  # 编码格式：float=浮点数, base64=Base64编码
) -> np.ndarray:
    """调用 NVIDIA NIM API 将文本转换为向量

    【参数说明】
    - texts: 要转换的文本列表，如 ["你好世界", "LightRAG"]
    - model: 使用的嵌入模型名称
    - input_type: 区分文档嵌入和查询嵌入（提高检索精度）

    【返回值】
    numpy 数组，形状为 (文本数量, 2048)，每行是一个文本的向量表示
    """
    # 如果提供了 API 密钥，设置到环境变量中
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    # 创建异步 OpenAI 客户端（指向 NVIDIA 的 API 地址）
    openai_async_client = (
        AsyncOpenAI() if base_url is None else AsyncOpenAI(base_url=base_url)
    )
    # 使用 async with 确保 HTTP 连接池在每次调用后正确释放
    # 避免每次调用都泄漏一个连接池（与 openai_embed 保持一致）
    async with openai_async_client:
        # 调用 NVIDIA 嵌入 API
        response = await openai_async_client.embeddings.create(
            model=model,  # 指定嵌入模型
            input=texts,  # 输入文本列表
            encoding_format=encode,  # 编码格式
            # NVIDIA 特有参数：输入类型和截断策略
            extra_body={"input_type": input_type, "truncate": trunc},
        )
        # 从响应中提取每个文本的嵌入向量，转为 numpy 数组返回
        return np.array([dp.embedding for dp in response.data])
