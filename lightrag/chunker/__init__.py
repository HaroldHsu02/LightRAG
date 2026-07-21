"""
chunker/__init__.py - LightRAG 分块策略模块

【文件作用】
本模块是 LightRAG 分块策略的入口，导出所有可用的分块函数。

【什么是分块（Chunking）？】
分块是将长文档切分成小块的过程。
因为 LLM 有上下文窗口限制，不能一次处理整篇文档，
所以需要先将文档切分成合适大小的小块，然后逐块提取知识。

【两种分块契约】

1. 传统契约 - chunking_by_token_size:
   保持历史 6 参数签名，用于外部提供的自定义分块函数。
   仅在 process_options 未指定分块策略时使用。

2. 文件分块契约 - 用于显式选择分块策略的文档：
   - "F" 策略: chunking_by_fixed_token - 固定 token 数分块
   - "R" 策略: chunking_by_recursive_character - 递归字符分块
   - "V" 策略: chunking_by_semantic_vector - 向量语义分块
   - "P" 策略: chunking_by_paragraph_semantic - 段落语义分块

【四种分块策略详解】
- F (Fixed): 按固定 token 数切分，最简单快速
- R (Recursive): 按分隔符层级递归切分，尊重段落/句子边界
- V (Vector): 用嵌入向量检测语义边界，最智能但最慢
- P (Paragraph): 按段落和标题结构切分，适合结构化文档

详见 docs/ParagraphSemanticChunking-zh.md 和 docs/FileProcessingConfiguration-zh.md
"""

# 导入段落语义分块函数（"P" 策略）
from lightrag.chunker.paragraph_semantic import chunking_by_paragraph_semantic
# 导入递归字符分块函数（"R" 策略）
from lightrag.chunker.recursive_character import (
    chunking_by_recursive_character,
)
# 导入向量语义分块函数（"V" 策略）
from lightrag.chunker.semantic_vector import chunking_by_semantic_vector
# 导入固定 token 分块函数（"F" 策略和传统契约）
from lightrag.chunker.token_size import (
    chunking_by_fixed_token,
    chunking_by_token_size,
)

# 定义模块的公开 API（from lightrag.chunker import * 时导出的名称）
__all__ = [
    "chunking_by_fixed_token",           # F 策略：固定 token 数分块
    "chunking_by_paragraph_semantic",    # P 策略：段落语义分块
    "chunking_by_recursive_character",   # R 策略：递归字符分块
    "chunking_by_semantic_vector",       # V 策略：向量语义分块
    "chunking_by_token_size",            # 传统契约：按 token 大小分块
]
