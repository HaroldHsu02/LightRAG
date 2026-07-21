"""
redis_impl.py - Redis 存储后端实现

【文件作用】
本文件实现了使用 Redis 作为 LightRAG 存储后端的功能。
Redis 是一个高性能的内存数据库，常用于缓存和快速数据存取。

本文件提供两种存储实现：
1. RedisKVStorage - 键值存储（存储 LLM 缓存、文本块、文档信息）
2. RedisDocStatusStorage - 文档状态存储（跟踪文档处理进度）

【什么是 Redis？】
Redis 是一个开源的内存数据结构存储系统，
支持字符串、哈希、列表、集合等多种数据类型。
特点是读写速度极快（数据存在内存中），
适合需要频繁访问的缓存场景。

【在 LightRAG 中的作用】
- KV 存储：缓存 LLM 的回复，避免重复调用大模型
- 文档状态：记录每个文档的处理进度（待处理/解析中/完成/失败）
"""
import os  # 操作系统接口（读取环境变量）
import logging  # 日志模块
from typing import Any, final, Union  # 类型提示
from dataclasses import dataclass  # 数据类装饰器
import pipmaster as pm  # 自动安装依赖的工具
import configparser  # 配置文件解析器
from contextlib import asynccontextmanager  # 异步上下文管理器
import threading  # 线程锁（用于连接池的线程安全）

# 自动安装 redis 依赖（如果未安装）
if not pm.is_installed("redis"):
    pm.install("redis")

# 导入 Redis 异步客户端（aioredis 已废弃，现在用 redis.asyncio）
from redis.asyncio import Redis, ConnectionPool  # type: ignore
from redis.exceptions import RedisError, ConnectionError, TimeoutError  # type: ignore
# 导入 LightRAG 工具函数
from lightrag.utils import (
    logger,  # 日志记录器
    get_pinyin_sort_key,  # 拼音排序键
    _cooperative_yield,  # 协作式让出（异步调度）
    validate_workspace,  # 工作空间名称验证
)

# 导入 LightRAG 基类和类型
from lightrag.base import (
    BaseKVStorage,  # 键值存储基类
    DocStatusStorage,  # 文档状态存储基类
    DocStatus,  # 文档状态枚举
    DocProcessingStatus,  # 文档处理状态数据类
)
from ..kg.shared_storage import get_data_init_lock  # 数据初始化锁
import json  # JSON 序列化/反序列化

# 导入 tenacity 重试库（网络操作失败时自动重试）
from tenacity import (
    retry,  # 重试装饰器
    stop_after_attempt,  # 停止条件：最大尝试次数
    wait_exponential,  # 等待策略：指数退避
    retry_if_exception_type,  # 重试条件：指定异常类型
    before_sleep_log,  # 重试前记录日志
)

# 读取配置文件（config.ini）
config = configparser.ConfigParser()
config.read("config.ini", "utf-8")

# ==================== Redis 连接池配置常量 ====================
# 通过环境变量配置，提供合理的默认值
MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "200"))  # 最大连接数
SOCKET_TIMEOUT = float(os.getenv("REDIS_SOCKET_TIMEOUT", "30.0"))  # 读写超时（秒）
SOCKET_CONNECT_TIMEOUT = float(os.getenv("REDIS_CONNECT_TIMEOUT", "10.0"))  # 连接超时（秒）
RETRY_ATTEMPTS = int(os.getenv("REDIS_RETRY_ATTEMPTS", "3"))  # 重试次数

# Redis 操作的重试装饰器
# 【什么是装饰器？】装饰器是 Python 的语法糖，用 @ 符号放在函数前面，
# 给函数添加额外功能（这里是自动重试）
# 【什么是指数退避？】每次重试等待时间翻倍（1s→2s→4s→8s），避免频繁重试
redis_retry = retry(
    stop=stop_after_attempt(RETRY_ATTEMPTS),  # 最多重试 N 次
    wait=wait_exponential(multiplier=1, min=1, max=8),  # 等待 1~8 秒（指数增长）
    retry=(  # 只对以下异常类型重试
        retry_if_exception_type(ConnectionError)  # 连接错误
        | retry_if_exception_type(TimeoutError)  # 超时错误
        | retry_if_exception_type(RedisError)  # Redis 一般错误
    ),
    before_sleep=before_sleep_log(logger, logging.WARNING),  # 重试前记录警告日志
)


# ==================== Redis 连接池管理器 ====================
# 【什么是连接池？】
# 创建数据库连接很耗时，连接池预先创建一批连接并复用，
# 避免每次操作都重新建立连接。
# 这个管理器确保同一个 Redis URL 只创建一个连接池（共享复用）。
class RedisConnectionManager:
    """共享 Redis 连接池管理器，避免为同一个 Redis URI 创建多个连接池"""

    _pools = {}  # 存储所有连接池（URL → 连接池）
    _pool_refs = {}  # 跟踪每个连接池的引用计数
    _lock = threading.Lock()  # 线程锁（保证多线程安全）

    @classmethod  # 类方法：属于类而非实例，用 cls 代替 self
    def get_pool(cls, redis_url: str) -> ConnectionPool:
        """获取或创建指定 Redis URL 的连接池"""
        with cls._lock:  # 加锁保证线程安全
            if redis_url not in cls._pools:
                # 首次访问该 URL：创建新连接池
                cls._pools[redis_url] = ConnectionPool.from_url(
                    redis_url,
                    max_connections=MAX_CONNECTIONS,  # 最大连接数
                    decode_responses=True,  # 自动解码响应为字符串
                    socket_timeout=SOCKET_TIMEOUT,  # 读写超时
                    socket_connect_timeout=SOCKET_CONNECT_TIMEOUT,  # 连接超时
                )
                cls._pool_refs[redis_url] = 0  # 初始化引用计数
                logger.info(f"Created shared Redis connection pool for {redis_url}")

            # 增加引用计数（表示又多了一个使用者）
            cls._pool_refs[redis_url] += 1
            logger.debug(
                f"Redis pool {redis_url} reference count: {cls._pool_refs[redis_url]}"
            )

        return cls._pools[redis_url]  # 返回连接池

    @classmethod
    def release_pool(cls, redis_url: str):
        """释放连接池的一个引用（引用计数减 1）"""
        with cls._lock:
            if redis_url in cls._pool_refs:
                cls._pool_refs[redis_url] -= 1  # 引用计数减 1
                logger.debug(
                    f"Redis pool {redis_url} reference count: {cls._pool_refs[redis_url]}"
                )

                # 如果没有更多引用，关闭连接池（释放资源）
                if cls._pool_refs[redis_url] <= 0:
                    try:
                        cls._pools[redis_url].disconnect()  # 断开所有连接
                        logger.info(
                            f"Closed Redis connection pool for {redis_url} (no more references)"
                        )
                    except Exception as e:
                        logger.error(f"Error closing Redis pool for {redis_url}: {e}")
                    finally:
                        # 无论如何都从字典中删除
                        del cls._pools[redis_url]
                        del cls._pool_refs[redis_url]

    @classmethod
    def close_all_pools(cls):
        """关闭所有连接池（用于程序退出时的清理）"""
        with cls._lock:
            for url, pool in cls._pools.items():
                try:
                    pool.disconnect()
                    logger.info(f"Closed Redis connection pool for {url}")
                except Exception as e:
                    logger.error(f"Error closing Redis pool for {url}: {e}")
            cls._pools.clear()  # 清空所有连接池
            cls._pool_refs.clear()  # 清空所有引用计数


# ==================== Redis 键值存储实现 ====================
# 【什么是键值存储？】
# 键值存储就像一个大字典：每个"键"(key)对应一个"值"(value)。
# 在 LightRAG 中用于缓存 LLM 回复、存储文本块等。
# @final 表示这个类不能被继承（是最终实现）
# @dataclass 自动生成 __init__ 等样板代码
@final
@dataclass
class RedisKVStorage(BaseKVStorage):
    def __post_init__(self):
        """初始化 Redis KV 存储（dataclass 创建后自动调用）"""
        validate_workspace(self.workspace)  # 验证工作空间名称合法性
        # 检查 REDIS_WORKSPACE 环境变量（优先级更高）
        # 允许管理员强制指定所有 Redis 存储实例的工作空间
        redis_workspace = os.environ.get("REDIS_WORKSPACE")
        if redis_workspace and redis_workspace.strip():
            # 使用环境变量值，覆盖传入的 workspace 参数
            effective_workspace = redis_workspace.strip()
            logger.info(
                f"Using REDIS_WORKSPACE environment variable: '{effective_workspace}' (overriding '{self.workspace}/{self.namespace}')"
            )
        else:
            # 使用初始化时传入的 workspace 参数
            effective_workspace = self.workspace
            if effective_workspace:
                logger.debug(
                    f"Using passed workspace parameter: '{effective_workspace}'"
                )

        # 构建最终命名空间（带工作空间前缀，用于数据隔离）
        # 保持原始 namespace 不变（用于类型检测逻辑）
        if effective_workspace:
            self.final_namespace = f"{effective_workspace}_{self.namespace}"
            logger.debug(
                f"Final namespace with workspace prefix: '{self.final_namespace}'"
            )
        else:
            # 工作空间为空时，final_namespace 等于原始 namespace
            self.final_namespace = self.namespace
            self.workspace = ""
            logger.debug(f"Final namespace (no workspace): '{self.final_namespace}'")

        # 获取 Redis 连接地址（优先环境变量，其次配置文件，最后默认值）
        self._redis_url = os.environ.get(
            "REDIS_URI", config.get("redis", "uri", fallback="redis://localhost:6379")
        )
        self._pool = None  # 连接池引用
        self._redis = None  # Redis 客户端实例
        self._initialized = False  # 是否已初始化

        try:
            # 使用共享连接池（避免重复创建）
            self._pool = RedisConnectionManager.get_pool(self._redis_url)
            self._redis = Redis(connection_pool=self._pool)  # 创建 Redis 客户端
            logger.info(
                f"[{self.workspace}] Initialized Redis KV storage for {self.namespace} using shared connection pool"
            )
        except Exception as e:
            # 初始化失败时清理资源
            if self._redis_url:
                RedisConnectionManager.release_pool(self._redis_url)
            logger.error(
                f"[{self.workspace}] Failed to initialize Redis KV storage: {e}"
            )
            raise  # 重新抛出异常

    async def initialize(self):
        """初始化 Redis 连接，并在需要时迁移旧版缓存结构"""
        async with get_data_init_lock():  # 加锁防止并发初始化
            if self._initialized:  # 已初始化则跳过
                return

            # 测试连接是否正常
            try:
                async with self._get_redis_connection() as redis:
                    await redis.ping()  # 发送 PING 命令测试连接
                    logger.info(
                        f"[{self.workspace}] Connected to Redis for namespace {self.namespace}"
                    )
                    self._initialized = True  # 标记为已初始化
            except Exception as e:
                logger.error(f"[{self.workspace}] Failed to connect to Redis: {e}")
                await self.close()  # 连接失败时清理
                raise

            # 如果是缓存命名空间，迁移旧版缓存结构
            if self.namespace.endswith("_cache"):
                try:
                    await self._migrate_legacy_cache_structure()
                except Exception as e:
                    logger.error(
                        f"[{self.workspace}] Failed to migrate legacy cache structure: {e}"
                    )
                    # 迁移失败不影响初始化，只记录日志

    @asynccontextmanager  # 异步上下文管理器装饰器
    async def _get_redis_connection(self):
        """安全的 Redis 操作上下文管理器（统一处理异常）"""
        if not self._redis:
            raise ConnectionError("Redis connection not initialized")

        try:
            # 使用已有的 Redis 实例（共享连接池）
            yield self._redis  # 将 Redis 实例交给调用者使用
        except ConnectionError as e:
            logger.error(
                f"[{self.workspace}] Redis connection error in {self.namespace}: {e}"
            )
            raise
        except RedisError as e:
            logger.error(
                f"[{self.workspace}] Redis operation error in {self.namespace}: {e}"
            )
            raise
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Unexpected error in Redis operation for {self.namespace}: {e}"
            )
            raise

    async def close(self):
        """Close the Redis connection and release pool reference to prevent resource leaks."""
        if hasattr(self, "_redis") and self._redis:
            try:
                await self._redis.close()
                logger.debug(
                    f"[{self.workspace}] Closed Redis connection for {self.namespace}"
                )
            except Exception as e:
                logger.error(f"[{self.workspace}] Error closing Redis connection: {e}")
            finally:
                self._redis = None

        # Release the pool reference (will auto-close pool if no more references)
        if hasattr(self, "_redis_url") and self._redis_url:
            RedisConnectionManager.release_pool(self._redis_url)
            self._pool = None
            logger.debug(
                f"[{self.workspace}] Released Redis connection pool reference for {self.namespace}"
            )

    # ==================== CRUD 操作方法 ====================
    # 【什么是 CRUD？】Create(创建)、Read(读取)、Update(更新)、Delete(删除)
    # 这是数据存储的四种基本操作

    async def __aenter__(self):
        """支持异步上下文管理器（async with 语法）"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """退出上下文时确保 Redis 资源被清理"""
        await self.close()

    @redis_retry  # 失败时自动重试
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """根据 ID 获取单条数据
        参数: id - 数据的唯一标识符
        返回: 数据字典，不存在则返回 None
        """
        async with self._get_redis_connection() as redis:
            try:
                # 从 Redis 获取数据（键格式：命名空间:ID）
                data = await redis.get(f"{self.final_namespace}:{id}")
                if data:
                    result = json.loads(data)  # JSON 字符串转为字典
                    # 确保时间字段存在（旧数据可能没有）
                    result.setdefault("create_time", 0)
                    result.setdefault("update_time", 0)
                    return result
                return None  # 数据不存在
            except json.JSONDecodeError as e:
                logger.error(f"[{self.workspace}] JSON decode error for id {id}: {e}")
                raise

    @redis_retry
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """批量获取多条数据
        参数: ids - ID 列表
        返回: 数据字典列表（不存在的为 None）
        """
        async with self._get_redis_connection() as redis:
            try:
                # 使用管道（pipeline）批量执行，减少网络往返
                pipe = redis.pipeline()
                for id in ids:
                    pipe.get(f"{self.final_namespace}:{id}")
                results = await pipe.execute()  # 一次性执行所有命令

                processed_results = []
                for result in results:
                    if result:
                        data = json.loads(result)
                        data.setdefault("create_time", 0)
                        data.setdefault("update_time", 0)
                        processed_results.append(data)
                    else:
                        processed_results.append(None)  # 不存在的返回 None

                return processed_results
            except json.JSONDecodeError as e:
                logger.error(f"[{self.workspace}] JSON decode error in batch get: {e}")
                raise

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """筛选出不存在的键（用于去重）
        参数: keys - 要检查的键集合
        返回: 不存在于 Redis 中的键集合
        """
        async with self._get_redis_connection() as redis:
            pipe = redis.pipeline()
            keys_list = list(keys)  # 集合转为列表（便于索引）
            for key in keys_list:
                pipe.exists(f"{self.final_namespace}:{key}")  # 检查键是否存在
            results = await pipe.execute()

            # 找出已存在的键，然后用原集合减去已存在的 = 不存在的
            existing_ids = {keys_list[i] for i, exists in enumerate(results) if exists}
            return set(keys) - existing_ids

    @redis_retry
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """插入或更新数据（upsert = update + insert）
        参数: data - {ID: 数据字典} 的映射
        【什么是 upsert？】如果数据已存在则更新，不存在则创建
        """
        if not data:  # 空数据直接返回
            return

        import time

        current_time = int(time.time())  # 获取当前 Unix 时间戳

        async with self._get_redis_connection() as redis:
            try:
                # 检查哪些键已存在（决定是创建还是更新）
                pipe = redis.pipeline()
                for i, k in enumerate(data.keys(), start=1):
                    pipe.exists(f"{self.final_namespace}:{k}")
                    await _cooperative_yield(i)  # 协作式让出（避免阻塞事件循环）
                exists_results = await pipe.execute()

                # 为数据添加时间戳
                for i, (k, v) in enumerate(data.items(), start=1):
                    # 对于 text_chunks 命名空间，确保 llm_cache_list 字段存在
                    if self.namespace.endswith("text_chunks"):
                        if "llm_cache_list" not in v:
                            v["llm_cache_list"] = []

                    # 根据键是否已存在设置时间戳
                    if exists_results[i - 1]:  # 键已存在，只更新 update_time
                        v["update_time"] = current_time
                    else:  # 新键，同时设置 create_time 和 update_time
                        v["create_time"] = current_time
                        v["update_time"] = current_time

                    v["_id"] = k  # 将 ID 存入数据中
                    await _cooperative_yield(i)

                # 存储数据（使用管道批量写入）
                pipe = redis.pipeline()
                for i, (k, v) in enumerate(data.items(), start=1):
                    pipe.set(f"{self.final_namespace}:{k}", json.dumps(v))  # 字典转 JSON 字符串
                    await _cooperative_yield(i)
                await pipe.execute()

            except json.JSONDecodeError as e:
                logger.error(f"[{self.workspace}] JSON decode error during upsert: {e}")
                raise

    async def index_done_callback(self) -> None:
        # Redis 自动处理持久化，无需额外操作
        pass

    async def is_empty(self) -> bool:
        """Check if the storage is empty for the current workspace and namespace

        Returns:
            bool: True if storage is empty, False otherwise
        """
        pattern = f"{self.final_namespace}:*"
        try:
            async with self._get_redis_connection() as redis:
                # Use scan to check if any keys exist
                async for key in redis.scan_iter(match=pattern, count=1):
                    return False  # Found at least one key
                return True  # No keys found
        except Exception as e:
            logger.error(f"[{self.workspace}] Error checking if storage is empty: {e}")
            return True

    async def delete(self, ids: list[str]) -> None:
        """Delete specific records from storage by their IDs"""
        if not ids:
            return

        async with self._get_redis_connection() as redis:
            pipe = redis.pipeline()
            for id in ids:
                pipe.delete(f"{self.final_namespace}:{id}")

            results = await pipe.execute()
            deleted_count = sum(results)
            logger.info(
                f"[{self.workspace}] Deleted {deleted_count} of {len(ids)} entries from {self.namespace}"
            )

    async def drop(self) -> dict[str, str]:
        """Drop the storage by removing all keys under the current namespace.

        Returns:
            dict[str, str]: Status of the operation with keys 'status' and 'message'
        """
        async with self._get_redis_connection() as redis:
            try:
                # Use SCAN to find all keys with the namespace prefix
                pattern = f"{self.final_namespace}:*"
                cursor = 0
                deleted_count = 0

                while True:
                    cursor, keys = await redis.scan(cursor, match=pattern, count=1000)
                    if keys:
                        # Delete keys in batches
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.delete(key)
                        results = await pipe.execute()
                        deleted_count += sum(results)

                    if cursor == 0:
                        break

                logger.info(
                    f"[{self.workspace}] Dropped {deleted_count} keys from {self.namespace}"
                )
                return {
                    "status": "success",
                    "message": f"{deleted_count} keys dropped",
                }

            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error dropping keys from {self.namespace}: {e}"
                )
                return {"status": "error", "message": str(e)}

    async def _migrate_legacy_cache_structure(self):
        """Migrate legacy nested cache structure to flattened structure for Redis

        Redis already stores data in a flattened way, but we need to check for
        legacy keys that might contain nested JSON structures and migrate them.

        Early exit if any flattened key is found (indicating migration already done).
        """
        from lightrag.utils import generate_cache_key

        async with self._get_redis_connection() as redis:
            # Get all keys for this namespace
            keys = await redis.keys(f"{self.final_namespace}:*")

            if not keys:
                return

            # Check if we have any flattened keys already - if so, skip migration
            has_flattened_keys = False
            keys_to_migrate = []

            for key in keys:
                # Extract the ID part (after namespace:)
                key_id = key.split(":", 1)[1]

                # Check if already in flattened format (contains exactly 2 colons for mode:cache_type:hash)
                if ":" in key_id and len(key_id.split(":")) == 3:
                    has_flattened_keys = True
                    break  # Early exit - migration already done

                # Get the data to check if it's a legacy nested structure
                data = await redis.get(key)
                if data:
                    try:
                        parsed_data = json.loads(data)
                        # Check if this looks like a legacy cache mode with nested structure
                        if isinstance(parsed_data, dict) and all(
                            isinstance(v, dict) and "return" in v
                            for v in parsed_data.values()
                        ):
                            keys_to_migrate.append((key, key_id, parsed_data))
                    except json.JSONDecodeError:
                        continue

            # If we found any flattened keys, assume migration is already done
            if has_flattened_keys:
                logger.debug(
                    f"[{self.workspace}] Found flattened cache keys in {self.namespace}, skipping migration"
                )
                return

            if not keys_to_migrate:
                return

            # Perform migration
            pipe = redis.pipeline()
            migration_count = 0

            for old_key, mode, nested_data in keys_to_migrate:
                # Delete the old key
                pipe.delete(old_key)

                # Create new flattened keys
                for cache_hash, cache_entry in nested_data.items():
                    cache_type = cache_entry.get("cache_type", "extract")
                    flattened_key = generate_cache_key(mode, cache_type, cache_hash)
                    full_key = f"{self.final_namespace}:{flattened_key}"
                    pipe.set(full_key, json.dumps(cache_entry))
                    migration_count += 1

            await pipe.execute()

            if migration_count > 0:
                logger.info(
                    f"[{self.workspace}] Migrated {migration_count} legacy cache entries to flattened structure in Redis"
                )


# ==================== Redis 文档状态存储实现 ====================
# 【什么是文档状态存储？】
# 跟踪每个文档的处理进度：
# PENDING(待处理) → PARSING(解析中) → PROCESSING(处理中) → PROCESSED(完成)
# 或任何阶段失败 → FAILED
# 前端界面通过读取这些状态显示文档处理进度
@final
@dataclass
class RedisDocStatusStorage(DocStatusStorage):
    """文档状态存储的 Redis 实现"""

    def __post_init__(self):
        """初始化 Redis 文档状态存储"""
        validate_workspace(self.workspace)  # 验证工作空间名称
        # 检查 REDIS_WORKSPACE 环境变量（优先级更高）
        redis_workspace = os.environ.get("REDIS_WORKSPACE")
        if redis_workspace and redis_workspace.strip():
            effective_workspace = redis_workspace.strip()
            logger.info(
                f"Using REDIS_WORKSPACE environment variable: '{effective_workspace}' (overriding '{self.workspace}/{self.namespace}')"
            )
        else:
            effective_workspace = self.workspace
            if effective_workspace:
                logger.debug(
                    f"Using passed workspace parameter: '{effective_workspace}'"
                )

        # 构建最终命名空间（带工作空间前缀，用于数据隔离）
        if effective_workspace:
            self.final_namespace = f"{effective_workspace}_{self.namespace}"
            logger.debug(
                f"[{self.workspace}] Final namespace with workspace prefix: '{self.namespace}'"
            )
        else:
            self.final_namespace = self.namespace
            self.workspace = "_"
            logger.debug(
                f"[{self.workspace}] Final namespace (no workspace): '{self.namespace}'"
            )

        # 获取 Redis 连接地址
        self._redis_url = os.environ.get(
            "REDIS_URI", config.get("redis", "uri", fallback="redis://localhost:6379")
        )
        self._pool = None  # 连接池
        self._redis = None  # Redis 客户端
        self._initialized = False  # 初始化标志

        try:
            # 使用共享连接池
            self._pool = RedisConnectionManager.get_pool(self._redis_url)
            self._redis = Redis(connection_pool=self._pool)
            logger.info(
                f"[{self.workspace}] Initialized Redis doc status storage for {self.namespace} using shared connection pool"
            )
        except Exception as e:
            if self._redis_url:
                RedisConnectionManager.release_pool(self._redis_url)
            logger.error(
                f"[{self.workspace}] Failed to initialize Redis doc status storage: {e}"
            )
            raise

    async def initialize(self):
        """初始化 Redis 连接"""
        async with get_data_init_lock():  # 防止并发初始化
            if self._initialized:
                return

            try:
                async with self._get_redis_connection() as redis:
                    await redis.ping()  # 测试连接
                    logger.info(
                        f"[{self.workspace}] Connected to Redis for doc status namespace {self.namespace}"
                    )
                    self._initialized = True
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Failed to connect to Redis for doc status: {e}"
                )
                await self.close()
                raise

    @asynccontextmanager
    async def _get_redis_connection(self):
        """安全的 Redis 操作上下文管理器"""
        if not self._redis:
            raise ConnectionError("Redis connection not initialized")

        try:
            yield self._redis
        except ConnectionError as e:
            logger.error(
                f"[{self.workspace}] Redis connection error in doc status {self.namespace}: {e}"
            )
            raise
        except RedisError as e:
            logger.error(
                f"[{self.workspace}] Redis operation error in doc status {self.namespace}: {e}"
            )
            raise
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Unexpected error in Redis doc status operation for {self.namespace}: {e}"
            )
            raise

    async def close(self):
        """Close the Redis connection and release pool reference to prevent resource leaks."""
        if hasattr(self, "_redis") and self._redis:
            try:
                await self._redis.close()
                logger.debug(
                    f"[{self.workspace}] Closed Redis connection for doc status {self.namespace}"
                )
            except Exception as e:
                logger.error(f"[{self.workspace}] Error closing Redis connection: {e}")
            finally:
                self._redis = None

        # Release the pool reference (will auto-close pool if no more references)
        if hasattr(self, "_redis_url") and self._redis_url:
            RedisConnectionManager.release_pool(self._redis_url)
            self._pool = None
            logger.debug(
                f"[{self.workspace}] Released Redis connection pool reference for doc status {self.namespace}"
            )

    async def __aenter__(self):
        """Support for async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Ensure Redis resources are cleaned up when exiting context."""
        await self.close()

    # ==================== 文档状态 CRUD 方法 ====================

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """返回需要处理的键（不在存储中或未成功处理的）"""
        async with self._get_redis_connection() as redis:
            pipe = redis.pipeline()
            keys_list = list(keys)
            for key in keys_list:
                pipe.exists(f"{self.final_namespace}:{key}")  # 检查是否存在
            results = await pipe.execute()
            # 返回不存在的键（需要处理的）
            existing_ids = {keys_list[i] for i, exists in enumerate(results) if exists}
            return set(keys) - existing_ids

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """批量获取文档状态数据"""
        ordered_results: list[dict[str, Any] | None] = []
        async with self._get_redis_connection() as redis:
            try:
                pipe = redis.pipeline()  # 使用管道批量获取
                for id in ids:
                    pipe.get(f"{self.final_namespace}:{id}")
                results = await pipe.execute()

                for result_data in results:
                    if result_data:
                        try:
                            ordered_results.append(json.loads(result_data))
                        except json.JSONDecodeError as e:
                            logger.error(
                                f"[{self.workspace}] JSON decode error in get_by_ids: {e}"
                            )
                            raise
                    else:
                        ordered_results.append(None)  # 不存在的返回 None
            except Exception as e:
                logger.error(f"[{self.workspace}] Error in get_by_ids: {e}")
                raise
        return ordered_results

    async def get_status_counts(self) -> dict[str, int]:
        """获取每个状态的文档数量（用于前端显示统计）"""
        # 初始化每个状态的计数为 0
        counts = {status.value: 0 for status in DocStatus}
        async with self._get_redis_connection() as redis:
            try:
                # 使用 SCAN 遍历命名空间下的所有键
                # 【为什么用 SCAN 而不是 KEYS？】KEYS 会阻塞服务器，SCAN 是渐进式遍历
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        # 批量获取所有值
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        # 统计各状态的文档数
                        for value in values:
                            if value:
                                try:
                                    doc_data = json.loads(value)
                                    status = doc_data.get("status")
                                    if status in counts:
                                        counts[status] += 1
                                except json.JSONDecodeError:
                                    continue  # 跳过解析失败的数据

                    if cursor == 0:  # SCAN 返回 0 表示遍历完成
                        break
            except Exception as e:
                logger.error(f"[{self.workspace}] Error getting status counts: {e}")

        return counts

    async def get_docs_by_status(
        self, status: DocStatus
    ) -> dict[str, DocProcessingStatus]:
        """获取指定状态的所有文档"""
        return await self.get_docs_by_statuses([status])

    async def get_docs_by_statuses(
        self, statuses: list[DocStatus]
    ) -> dict[str, DocProcessingStatus]:
        """获取匹配任意指定状态的所有文档（单次 SCAN 遍历）

        Redis 没有服务器端的多值筛选，所以需要在 Python 中获取并过滤。
        这个实现用一次 SCAN + 管道 GET 遍历所有键，比每个状态单独 SCAN 更高效。
        """
        if not statuses:
            return {}
        status_values = {s.value for s in statuses}  # 状态值集合
        result = {}
        async with self._get_redis_connection() as redis:
            try:
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        for key, value in zip(keys, values):
                            if not value:
                                continue
                            try:
                                doc_data = json.loads(value)
                                # 只保留匹配状态的文档
                                if doc_data.get("status") not in status_values:
                                    continue
                                doc_id = key.split(":", 1)[1]  # 提取文档 ID
                                data = doc_data.copy()
                                data.pop("content", None)  # 移除大文本内容（节省内存）
                                # 确保必要字段存在
                                if "file_path" not in data:
                                    data["file_path"] = "no-file-path"
                                if "metadata" not in data:
                                    data["metadata"] = {}
                                if "error_msg" not in data:
                                    data["error_msg"] = None
                                result[doc_id] = DocProcessingStatus(**data)
                            except (json.JSONDecodeError, KeyError) as e:
                                logger.error(
                                    f"[{self.workspace}] Error processing document {key}: {e}"
                                )
                                continue

                    if cursor == 0:
                        break
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] SCAN interrupted while fetching docs by statuses "
                    f"— result is incomplete ({len(result)} documents collected): {e!r}"
                )
                raise

        return result

    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents with a specific track_id"""
        result = {}
        async with self._get_redis_connection() as redis:
            try:
                # Use SCAN to iterate through all keys in the namespace
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        # Get all values in batch
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        # Filter by track_id and create DocProcessingStatus objects
                        for key, value in zip(keys, values):
                            if value:
                                try:
                                    doc_data = json.loads(value)
                                    if doc_data.get("track_id") == track_id:
                                        # Extract document ID from key
                                        doc_id = key.split(":", 1)[1]

                                        # Make a copy of the data to avoid modifying the original
                                        data = doc_data.copy()
                                        # Remove deprecated content field if it exists
                                        data.pop("content", None)
                                        # If file_path is not in data, use document id as file path
                                        if "file_path" not in data:
                                            data["file_path"] = "no-file-path"
                                        # Ensure new fields exist with default values
                                        if "metadata" not in data:
                                            data["metadata"] = {}
                                        if "error_msg" not in data:
                                            data["error_msg"] = None

                                        result[doc_id] = DocProcessingStatus(**data)
                                except (json.JSONDecodeError, KeyError) as e:
                                    logger.error(
                                        f"[{self.workspace}] Error processing document {key}: {e}"
                                    )
                                    continue

                    if cursor == 0:
                        break
            except Exception as e:
                logger.error(f"[{self.workspace}] Error getting docs by track_id: {e}")

        return result

    async def index_done_callback(self) -> None:
        """Redis handles persistence automatically"""
        pass

    async def is_empty(self) -> bool:
        """Check if the storage is empty for the current workspace and namespace

        Returns:
            bool: True if storage is empty, False otherwise
        """
        pattern = f"{self.final_namespace}:*"
        try:
            async with self._get_redis_connection() as redis:
                # Use scan to check if any keys exist
                async for key in redis.scan_iter(match=pattern, count=1):
                    return False  # Found at least one key
                return True  # No keys found
        except Exception as e:
            logger.error(f"[{self.workspace}] Error checking if storage is empty: {e}")
            return True

    @redis_retry
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Insert or update document status data"""
        if not data:
            return

        logger.debug(
            f"[{self.workspace}] Inserting {len(data)} records to {self.namespace}"
        )
        async with self._get_redis_connection() as redis:
            try:
                # Ensure chunks_list field exists for new documents
                for i, (doc_id, doc_data) in enumerate(data.items(), start=1):
                    if "chunks_list" not in doc_data:
                        doc_data["chunks_list"] = []
                    await _cooperative_yield(i)

                pipe = redis.pipeline()
                for i, (k, v) in enumerate(data.items(), start=1):
                    pipe.set(f"{self.final_namespace}:{k}", json.dumps(v))
                    await _cooperative_yield(i)
                await pipe.execute()
            except json.JSONDecodeError as e:
                logger.error(f"[{self.workspace}] JSON decode error during upsert: {e}")
                raise

    @redis_retry
    async def get_by_id(self, id: str) -> Union[dict[str, Any], None]:
        async with self._get_redis_connection() as redis:
            try:
                data = await redis.get(f"{self.final_namespace}:{id}")
                return json.loads(data) if data else None
            except json.JSONDecodeError as e:
                logger.error(f"[{self.workspace}] JSON decode error for id {id}: {e}")
                raise

    async def delete(self, doc_ids: list[str]) -> None:
        """Delete specific records from storage by their IDs"""
        if not doc_ids:
            return

        async with self._get_redis_connection() as redis:
            pipe = redis.pipeline()
            for doc_id in doc_ids:
                pipe.delete(f"{self.final_namespace}:{doc_id}")

            results = await pipe.execute()
            deleted_count = sum(results)
            logger.info(
                f"[{self.workspace}] Deleted {deleted_count} of {len(doc_ids)} doc status entries from {self.namespace}"
            )

    async def get_docs_paginated(
        self,
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
        page: int = 1,
        page_size: int = 50,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> tuple[list[tuple[str, DocProcessingStatus]], int]:
        """Get documents with pagination support

        Args:
            status_filter: Filter by document status, None for all statuses
            page: Page number (1-based)
            page_size: Number of documents per page (10-200)
            sort_field: Field to sort by ('created_at', 'updated_at', 'id')
            sort_direction: Sort direction ('asc' or 'desc')

        Returns:
            Tuple of (list of (doc_id, DocProcessingStatus) tuples, total_count)
        """
        status_filter_values = self.resolve_status_filter_values(
            status_filter=status_filter,
            status_filters=status_filters,
        )

        # Validate parameters
        if page < 1:
            page = 1
        if page_size < 10:
            page_size = 10
        elif page_size > 200:
            page_size = 200

        if sort_field not in ["created_at", "updated_at", "id", "file_path"]:
            sort_field = "updated_at"

        if sort_direction.lower() not in ["asc", "desc"]:
            sort_direction = "desc"

        # For Redis, we need to load all data and sort/filter in memory
        all_docs = []
        total_count = 0

        async with self._get_redis_connection() as redis:
            try:
                # Use SCAN to iterate through all keys in the namespace
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        # Get all values in batch
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        # Process documents
                        for key, value in zip(keys, values):
                            if value:
                                try:
                                    doc_data = json.loads(value)

                                    # Apply status filter
                                    if (
                                        status_filter_values is not None
                                        and doc_data.get("status")
                                        not in status_filter_values
                                    ):
                                        continue

                                    # Extract document ID from key
                                    doc_id = key.split(":", 1)[1]

                                    # Prepare document data
                                    data = doc_data.copy()
                                    data.pop("content", None)
                                    if "file_path" not in data:
                                        data["file_path"] = "no-file-path"
                                    if "metadata" not in data:
                                        data["metadata"] = {}
                                    if "error_msg" not in data:
                                        data["error_msg"] = None

                                    # Calculate sort key for sorting (but don't add to data)
                                    if sort_field == "id":
                                        sort_key = doc_id
                                    elif sort_field == "file_path":
                                        # Use pinyin sorting for file_path field to support Chinese characters
                                        file_path_value = data.get(sort_field, "")
                                        sort_key = get_pinyin_sort_key(file_path_value)
                                    else:
                                        sort_key = data.get(sort_field, "")

                                    doc_status = DocProcessingStatus(**data)
                                    all_docs.append((doc_id, doc_status, sort_key))

                                except (json.JSONDecodeError, KeyError) as e:
                                    logger.error(
                                        f"[{self.workspace}] Error processing document {key}: {e}"
                                    )
                                    continue

                    if cursor == 0:
                        break

            except Exception as e:
                logger.error(f"[{self.workspace}] Error getting paginated docs: {e}")
                return [], 0

        # Sort documents using the separate sort key
        reverse_sort = sort_direction.lower() == "desc"
        all_docs.sort(key=lambda x: x[2], reverse=reverse_sort)

        # Remove sort key from tuples and keep only (doc_id, doc_status)
        all_docs = [(doc_id, doc_status) for doc_id, doc_status, _ in all_docs]

        total_count = len(all_docs)

        # Apply pagination
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        paginated_docs = all_docs[start_idx:end_idx]

        return paginated_docs, total_count

    async def get_all_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status for all documents

        Returns:
            Dictionary mapping status names to counts, including 'all' field
        """
        counts = await self.get_status_counts()

        # Add 'all' field with total count
        total_count = sum(counts.values())
        counts["all"] = total_count

        return counts

    async def get_doc_by_file_path(self, file_path: str) -> Union[dict[str, Any], None]:
        """Get document by file path

        Args:
            file_path: The file path to search for

        Returns:
            Union[dict[str, Any], None]: Document data if found, None otherwise
            Returns the same format as get_by_id method
        """
        async with self._get_redis_connection() as redis:
            try:
                # Use SCAN to iterate through all keys in the namespace
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        # Get all values in batch
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        # Check each document for matching file_path
                        for value in values:
                            if value:
                                try:
                                    doc_data = json.loads(value)
                                    if doc_data.get("file_path") == file_path:
                                        return doc_data
                                except json.JSONDecodeError as e:
                                    logger.error(
                                        f"[{self.workspace}] JSON decode error in get_doc_by_file_path: {e}"
                                    )
                                    continue

                    if cursor == 0:
                        break

                return None
            except Exception as e:
                logger.error(f"[{self.workspace}] Error in get_doc_by_file_path: {e}")
                return None

    async def get_doc_by_file_basename(
        self, basename: str
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """Find an existing record whose canonical basename matches.

        The caller is responsible for passing an already-canonical basename.
        Stored ``file_path`` values are canonicalized by the business layer, so
        this lookup intentionally performs an exact match only.
        """
        if not basename:
            return None
        if basename == "unknown_source":
            return None

        async with self._get_redis_connection() as redis:
            try:
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        for key, value in zip(keys, values):
                            if not value:
                                continue
                            try:
                                doc_data = json.loads(value)
                            except json.JSONDecodeError as e:
                                logger.error(
                                    f"[{self.workspace}] JSON decode error in get_doc_by_file_basename: {e}"
                                )
                                continue
                            if doc_data.get("file_path") == basename:
                                doc_id = key.split(":", 1)[1]
                                return doc_id, doc_data

                    if cursor == 0:
                        break

                return None
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error in get_doc_by_file_basename: {e}"
                )
                return None

    async def get_doc_by_content_hash(
        self, content_hash: str
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """Find an existing record whose content_hash field matches."""
        if not content_hash:
            return None

        async with self._get_redis_connection() as redis:
            try:
                cursor = 0
                while True:
                    cursor, keys = await redis.scan(
                        cursor, match=f"{self.final_namespace}:*", count=1000
                    )
                    if keys:
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.get(key)
                        values = await pipe.execute()

                        for key, value in zip(keys, values):
                            if not value:
                                continue
                            try:
                                doc_data = json.loads(value)
                            except json.JSONDecodeError as e:
                                logger.error(
                                    f"[{self.workspace}] JSON decode error in get_doc_by_content_hash: {e}"
                                )
                                continue
                            if doc_data.get("content_hash") == content_hash:
                                doc_id = key.split(":", 1)[1]
                                return doc_id, doc_data

                    if cursor == 0:
                        break

                return None
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error in get_doc_by_content_hash: {e}"
                )
                return None

    async def drop(self) -> dict[str, str]:
        """Drop all document status data from storage and clean up resources"""
        try:
            async with self._get_redis_connection() as redis:
                # Use SCAN to find all keys with the namespace prefix
                pattern = f"{self.final_namespace}:*"
                cursor = 0
                deleted_count = 0

                while True:
                    cursor, keys = await redis.scan(cursor, match=pattern, count=1000)
                    if keys:
                        # Delete keys in batches
                        pipe = redis.pipeline()
                        for key in keys:
                            pipe.delete(key)
                        results = await pipe.execute()
                        deleted_count += sum(results)

                    if cursor == 0:
                        break

                logger.info(
                    f"[{self.workspace}] Dropped {deleted_count} doc status keys from {self.namespace}"
                )
                return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping doc status {self.namespace}: {e}"
            )
            return {"status": "error", "message": str(e)}
