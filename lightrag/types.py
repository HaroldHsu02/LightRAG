"""
types.py - LightRAG 核心数据类型定义

【文件作用】
本文件定义了 LightRAG 中使用的核心数据结构：
- ExtractedEntity: 从文本中提取的实体（如人名、地名、组织）
- ExtractedRelationship: 实体之间的关系（如"属于"、"位于"）
- EntityExtractionResult: 实体/关系提取的完整结果
- KnowledgeGraph: 知识图谱结构（节点 + 边）

【什么是 Pydantic？】
Pydantic 是 Python 的数据验证库，用 BaseModel 定义数据模型。
它会自动验证数据类型，并提供 JSON 序列化/反序列化功能。
这些模型也用于指导 LLM 输出结构化数据。
"""
from __future__ import annotations  # 支持新式类型注解

from pydantic import BaseModel, Field  # Pydantic 数据模型和字段描述
from typing import Any, Optional  # 类型提示


# ==================== 实体提取相关类型 ====================

class ExtractedEntity(BaseModel):
    """从文本中提取的单个实体
    
    【什么是实体？】
    实体是文本中有意义的名词，如：
    - 人物："张三"、"爱因斯坦"
    - 地点："北京"、"太平洋"
    - 组织："联合国"、"清华大学"
    - 概念："相对论"、"人工智能"
    """

    entity_name: str = Field(
        description="Name of the entity. Use title case for case-insensitive names."
    )  # 实体名称（如 "Albert Einstein"）
    entity_type: str = Field(description="Type/category of the entity.")  # 实体类型（如 "PERSON"、"ORGANIZATION"）
    entity_description: str = Field(
        description="Concise yet comprehensive description of the entity based on the input text."
    )  # 实体描述（基于文本的简洁描述）


class ExtractedRelationship(BaseModel):
    """两个实体之间的关系
    
    【什么是关系？】
    关系描述了两个实体之间的联系，如：
    - "张三" --[就职于]--> "清华大学"
    - "北京" --[位于]--> "中国"
    - "爱因斯坦" --[提出]--> "相对论"
    """

    source_entity: str = Field(
        description="Name of the source entity in the relationship."
    )  # 源实体名称（关系的起点）
    target_entity: str = Field(
        description="Name of the target entity in the relationship."
    )  # 目标实体名称（关系的终点）
    relationship_keywords: str = Field(
        description="Comma-separated high-level keywords summarizing the relationship."
    )  # 关系关键词（逗号分隔，如 "工作, employment"）
    relationship_description: str = Field(
        description="Concise explanation of the relationship between source and target entities."
    )  # 关系描述（简洁解释两个实体的关系）


class EntityExtractionResult(BaseModel):
    """实体和关系提取的完整结果
    
    LLM 从一段文本中提取的所有实体和关系的集合。
    这是知识图谱构建的基础数据。
    """

    entities: list[ExtractedEntity] = Field(
        default_factory=list,  # 默认为空列表
        description="List of entities extracted from the input text.",
    )  # 提取的实体列表
    relationships: list[ExtractedRelationship] = Field(
        default_factory=list,
        description="List of relationships between entities extracted from the input text.",
    )  # 提取的关系列表


# ==================== 知识图谱相关类型 ====================

class KnowledgeGraphNode(BaseModel):
    """知识图谱节点（代表一个实体）"""
    id: str  # 节点唯一标识符
    labels: list[str]  # 节点标签（如 ["PERSON", "SCIENTIST"]）
    properties: dict[str, Any]  # 节点属性（其他任意数据）


class KnowledgeGraphEdge(BaseModel):
    """知识图谱边（代表两个实体之间的关系）"""
    id: str  # 边唯一标识符
    type: Optional[str]  # 边类型（如 "WORKS_AT"、"LOCATED_IN"）
    source: str  # 源节点 ID（边的起点）
    target: str  # 目标节点 ID（边的终点）
    properties: dict[str, Any]  # 边属性（其他任意数据）


class KnowledgeGraph(BaseModel):
    """知识图谱完整结构（节点 + 边的集合）
    
    这是 LightRAG 的核心数据结构，
    存储了从文档中提取的所有实体和关系。
    """
    nodes: list[KnowledgeGraphNode] = []  # 所有节点（实体）
    edges: list[KnowledgeGraphEdge] = []  # 所有边（关系）
    is_truncated: bool = False  # 是否被截断（数据太大时只返回部分）
