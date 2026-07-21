"""Azure OpenAI 兼容层

【文件作用】
本文件是一个“薄包装”模块，提供向后兼容性。

【什么是向后兼容？】
早期版本的 LightRAG 中，Azure OpenAI 的实现在这个文件里。
后来代码重构，将实现统一移到了 lightrag/llm/openai.py 中。
但已有用户的代码可能还在用：
    from lightrag.llm.azure_openai import azure_openai_complete
为了让这些旧代码继续工作，本文件重新导出这些函数。

【实际实现在哪里？】
所有核心逻辑都在 lightrag/llm/openai.py 中，
本文件只是“转发”导入。
"""

# 从 openai.py 中重新导出 Azure OpenAI 相关函数
from lightrag.llm.openai import (
    azure_openai_complete_if_cache,  # Azure OpenAI 对话（带缓存）
    azure_openai_complete,           # Azure OpenAI 对话（直接调用）
    azure_openai_embed,              # Azure OpenAI 文本嵌入
)

# __all__ 定义“from lightrag.llm.azure_openai import *”时导出的名称
__all__ = [
    "azure_openai_complete_if_cache",
    "azure_openai_complete",
    "azure_openai_embed",
]
