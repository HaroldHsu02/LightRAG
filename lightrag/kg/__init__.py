"""LightRAG 存储层注册表 —— 所有存储后端的"目录"

【文件作用】
本文件定义了 LightRAG 支持的所有存储后端实现。
就像解析器注册表一样，这里记录了：
1. 每种存储类型有哪些实现可选
2. 每种实现需要哪些环境变量
3. 每种实现的代码在哪个模块

【四种存储类型】
LightRAG 使用 4 种存储类型，每种都可以选择不同的后端：
- KV_STORAGE: 键值存储（LLM 缓存、文本块、文档信息）
- GRAPH_STORAGE: 图存储（实体-关系知识图谱）
- VECTOR_STORAGE: 向量存储（嵌入向量，用于相似度搜索）
- DOC_STATUS_STORAGE: 文档状态存储（跟踪文档处理进度）

【默认后端（无需外部服务）】
- JsonKVStorage: JSON 文件存储
- NetworkXStorage: NetworkX 内存图
- NanoVectorDBStorage: 轻量级向量数据库
- JsonDocStatusStorage: JSON 文件状态存储
"""

# ==================== 存储实现注册表 ====================
# 每种存储类型及其兼容的实现列表
STORAGE_IMPLEMENTATIONS = {
    # --- 键值存储（Key-Value Storage） ---
    # 用于存储：LLM 响应缓存、文本块、文档元数据
    "KV_STORAGE": {
        "implementations": [
            "JsonKVStorage",          # JSON 文件存储（默认，无需外部服务）
            "RedisKVStorage",         # Redis 内存数据库
            "PGKVStorage",            # PostgreSQL 关系数据库
            "MongoKVStorage",         # MongoDB 文档数据库
            "OpenSearchKVStorage",    # OpenSearch 搜索引擎
        ],
        "required_methods": ["get_by_id", "upsert"],  # 必须实现的方法
    },
    # --- 图存储（Graph Storage） ---
    # 用于存储：实体和关系组成的知识图谱
    "GRAPH_STORAGE": {
        "implementations": [
            "NetworkXStorage",        # NetworkX 内存图（默认，无需外部服务）
            "Neo4JStorage",           # Neo4j 图数据库
            "PGGraphStorage",         # PostgreSQL + AGE 图扩展
            "MongoGraphStorage",      # MongoDB 图存储
            "MemgraphStorage",        # Memgraph 图数据库
            "OpenSearchGraphStorage", # OpenSearch 图存储
        ],
        "required_methods": ["upsert_node", "upsert_edge"],  # 必须实现的方法
    },
    # --- 向量存储（Vector Storage） ---
    # 用于存储：实体/关系/文本块的嵌入向量，支持相似度搜索
    "VECTOR_STORAGE": {
        "implementations": [
            "NanoVectorDBStorage",       # 轻量级向量数据库（默认，无需外部服务）
            "MilvusVectorDBStorage",     # Milvus 向量数据库
            "PGVectorStorage",           # PostgreSQL + pgvector 扩展
            "FaissVectorDBStorage",      # Facebook FAISS 向量搜索
            "QdrantVectorDBStorage",     # Qdrant 向量数据库
            "MongoVectorDBStorage",      # MongoDB 向量搜索
            "OpenSearchVectorDBStorage", # OpenSearch 向量搜索
        ],
        "required_methods": ["query", "upsert"],  # 必须实现的方法
    },
    # --- 文档状态存储（Document Status Storage） ---
    # 用于跟踪：文档的处理状态（PENDING/PARSING/PROCESSING/PROCESSED/FAILED）
    "DOC_STATUS_STORAGE": {
        "implementations": [
            "JsonDocStatusStorage",       # JSON 文件存储（默认）
            "RedisDocStatusStorage",      # Redis
            "PGDocStatusStorage",         # PostgreSQL
            "MongoDocStatusStorage",      # MongoDB
            "OpenSearchDocStatusStorage", # OpenSearch
        ],
        "required_methods": ["get_docs_by_status"],  # 必须实现的方法
    },
}

# ==================== 存储实现的环境变量需求 ====================
# 每种存储实现需要配置的环境变量（空列表 = 无需外部服务）
STORAGE_ENV_REQUIREMENTS: dict[str, list[str]] = {
    # --- KV 存储实现 ---
    "JsonKVStorage": [],              # 无需外部服务（纯文件存储）
    "MongoKVStorage": [               # MongoDB 需要连接信息
        "MONGO_URI",                  # MongoDB 连接字符串
        "MONGO_DATABASE",             # 数据库名称
    ],
    "RedisKVStorage": ["REDIS_URI"],  # Redis 连接字符串
    "PGKVStorage": ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
    # --- 图存储实现 ---
    "NetworkXStorage": [],            # 无需外部服务（内存图）
    "Neo4JStorage": ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"],
    "MongoGraphStorage": ["MONGO_URI", "MONGO_DATABASE"],
    "MemgraphStorage": ["MEMGRAPH_URI"],
    "AGEStorage": ["AGE_POSTGRES_DB", "AGE_POSTGRES_USER", "AGE_POSTGRES_PASSWORD"],
    "PGGraphStorage": ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
    # --- 向量存储实现 ---
    "NanoVectorDBStorage": [],        # 无需外部服务（本地向量库）
    "MilvusVectorDBStorage": ["MILVUS_URI", "MILVUS_DB_NAME"],
    "PGVectorStorage": ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
    "FaissVectorDBStorage": [],       # 无需外部服务（本地 FAISS）
    "QdrantVectorDBStorage": ["QDRANT_URL"],  # QDRANT_API_KEY 可选
    "MongoVectorDBStorage": ["MONGO_URI", "MONGO_DATABASE"],
    # --- 文档状态存储实现 ---
    "JsonDocStatusStorage": [],       # 无需外部服务
    "RedisDocStatusStorage": ["REDIS_URI"],
    "PGDocStatusStorage": ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"],
    "MongoDocStatusStorage": ["MONGO_URI", "MONGO_DATABASE"],
    # --- OpenSearch 存储实现（所有类型都需要 OPENSEARCH_HOSTS） ---
    "OpenSearchKVStorage": ["OPENSEARCH_HOSTS"],
    "OpenSearchDocStatusStorage": ["OPENSEARCH_HOSTS"],
    "OpenSearchGraphStorage": ["OPENSEARCH_HOSTS"],
    "OpenSearchVectorDBStorage": ["OPENSEARCH_HOSTS"],
}

# ==================== 存储实现模块映射 ====================
# 存储类名 → 所在模块的相对路径
# 用于 get_storage_class() 动态导入对应的实现类
STORAGES = {
    # 默认后端（无需外部服务）
    "NetworkXStorage": ".kg.networkx_impl",          # 图存储
    "JsonKVStorage": ".kg.json_kv_impl",             # 键值存储
    "NanoVectorDBStorage": ".kg.nano_vector_db_impl", # 向量存储
    "JsonDocStatusStorage": ".kg.json_doc_status_impl", # 文档状态
    # Neo4j 图数据库
    "Neo4JStorage": ".kg.neo4j_impl",
    # Milvus 向量数据库
    "MilvusVectorDBStorage": ".kg.milvus_impl",
    # MongoDB（支持所有 4 种存储类型）
    "MongoKVStorage": ".kg.mongo_impl",
    "MongoDocStatusStorage": ".kg.mongo_impl",
    "MongoGraphStorage": ".kg.mongo_impl",
    "MongoVectorDBStorage": ".kg.mongo_impl",
    # Redis（KV + 文档状态）
    "RedisKVStorage": ".kg.redis_impl",
    "RedisDocStatusStorage": ".kg.redis_impl",
    # Chroma 向量数据库（已废弃）
    "ChromaVectorDBStorage": ".kg.chroma_impl",
    # PostgreSQL（支持所有 4 种存储类型）
    "PGKVStorage": ".kg.postgres_impl",
    "PGVectorStorage": ".kg.postgres_impl",
    "AGEStorage": ".kg.age_impl",
    "PGGraphStorage": ".kg.postgres_impl",
    "PGDocStatusStorage": ".kg.postgres_impl",
    # FAISS 向量搜索
    "FaissVectorDBStorage": ".kg.faiss_impl",
    # Qdrant 向量数据库
    "QdrantVectorDBStorage": ".kg.qdrant_impl",
    # Memgraph 图数据库
    "MemgraphStorage": ".kg.memgraph_impl",
    # OpenSearch（支持所有 4 种存储类型）
    "OpenSearchKVStorage": ".kg.opensearch_impl",
    "OpenSearchDocStatusStorage": ".kg.opensearch_impl",
    "OpenSearchGraphStorage": ".kg.opensearch_impl",
    "OpenSearchVectorDBStorage": ".kg.opensearch_impl",
}


def verify_storage_implementation(storage_type: str, storage_name: str) -> None:
    """验证存储实现是否与指定的存储类型兼容

    【作用】
    检查用户配置的存储实现是否属于对应的存储类型。
    例如：不能把 "JsonKVStorage"（KV 存储）用作 GRAPH_STORAGE。

    参数:
        storage_type: 存储类型（"KV_STORAGE"、"GRAPH_STORAGE" 等）
        storage_name: 存储实现名称（如 "JsonKVStorage"）

    异常:
        ValueError: 存储类型未知或实现不兼容时抛出
    """
    # 检查存储类型是否存在
    if storage_type not in STORAGE_IMPLEMENTATIONS:
        raise ValueError(f"Unknown storage type: {storage_type}")

    # 检查实现是否在该类型的兼容列表中
    storage_info = STORAGE_IMPLEMENTATIONS[storage_type]
    if storage_name not in storage_info["implementations"]:
        raise ValueError(
            f"Storage implementation '{storage_name}' is not compatible with {storage_type}. "
            f"Compatible implementations are: {', '.join(storage_info['implementations'])}"
        )
