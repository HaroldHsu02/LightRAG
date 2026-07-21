"""
networkx_impl.py - 基于 NetworkX 的知识图谱存储实现

【文件作用】
本文件实现了 LightRAG 的默认图存储后端：
用 NetworkX 库在内存中构建知识图谱，并保存为 GraphML 文件。

【什么是知识图谱（Knowledge Graph）？】
知识图谱是用"图"结构表示知识的方式：
- 节点（Node）：表示实体，如"张三""北京"
- 边（Edge）：表示关系，如"张三 → 就职于 → 公司A"

【什么是 NetworkX？】
NetworkX 是 Python 的图数据结构库，
提供创建、操作、分析图的功能。
LightRAG 用它存储实体和关系组成的知识图谱。

【什么是 GraphML？】
GraphML 是一种基于 XML 的图文件格式，
用于将图保存到磁盘（持久化）。

【存储模型】
- 内存中：一个 networkx.Graph 实例
- 磁盘上：一个 GraphML 文件（graph_<namespace>.graphml）
- 跨进程同步：通过原子文件写入 + 更新标志实现

【并发约束】
1. 每个工作空间只有一个写入者（由管道 busy 标志保证）
2. 只读进程只需最终一致性（写入者提交后能看到数据）
"""

import os  # 操作系统接口
from collections import deque  # 双端队列（用于广度优先搜索）
from dataclasses import dataclass  # 数据类装饰器
from typing import final  # 类型提示（final 表示不可继承）

# 导入原子写入和孤儿临时文件清理
from lightrag.file_atomic import atomic_write, reap_orphan_tmp_files
# 导入知识图谱类型定义
from lightrag.types import KnowledgeGraph, KnowledgeGraphNode, KnowledgeGraphEdge
# 导入日志和工作空间验证
from lightrag.utils import logger, validate_workspace
# 导入图存储抽象基类
from lightrag.base import BaseGraphStorage
import networkx as nx  # NetworkX 图库
# 从共享存储导入跨进程同步工具
from .shared_storage import (
    get_namespace_lock,        # 获取命名空间锁
    get_update_flag,           # 获取更新标志
    set_all_update_flags,      # 设置所有进程的更新标志
)

from dotenv import load_dotenv  # 加载 .env 环境变量文件

# 加载当前文件夹中的 .env 文件
# 允许每个 LightRAG 实例使用不同的 .env 文件
# 操作系统环境变量优先于 .env 文件
load_dotenv(dotenv_path=".env", override=False)


@final
@dataclass
class NetworkXStorage(BaseGraphStorage):
    """File-backed knowledge-graph storage built on ``networkx.Graph``.

    Storage model:
        A single ``networkx.Graph`` instance lives in process memory; its
        full state is serialized to one GraphML file at
        ``working_dir/[workspace/]graph_<namespace>.graphml``. That GraphML
        file is the **only** cross-process synchronization surface — there
        is no shared memory, no message bus, and no network channel
        between processes. Cross-process visibility is mediated by (a) an
        atomic file write at commit time and (b) a per-namespace
        ``storage_updated`` flag distributed through
        ``lightrag.kg.shared_storage``.

    Concurrency invariants (the code in this file is correct *only* while
    all three hold):
        1. **Single writer per workspace.** The document pipeline's
           ``busy`` / ``destructive_busy`` flags (see ``AGENTS.md``
           *Pipeline concurrency contract*) guarantee at most one process
           performs ``upsert_*`` / ``delete_*`` / ``remove_*`` /
           ``index_done_callback`` at any time. Every other process is
           read-only.
        2. **Eventual consistency is sufficient.** Read-only processes
           only need to observe the writer's data *after* the writer's
           ``index_done_callback`` completes. Reads landing in the gap
           between a writer's in-memory mutation and its commit may
           legitimately return the pre-update snapshot.
        3. **networkx operations are fully synchronous.** Under a
           single-threaded asyncio event loop, ``graph.add_node`` /
           ``graph.remove_node`` / ``graph.degree`` / etc. cannot be
           preempted by another coroutine, which gives them implicit
           mutual exclusion over ``self._graph``. This is why the methods
           below don't have to hold ``_storage_lock`` while calling into
           ``graph``.

    Cross-process sync protocol (identical in shape to
    ``NanoVectorDBStorage`` — see that class's docstring for the canonical
    description):
        Writer side (``index_done_callback``):
            1. ``write_nx_graph`` atomically writes the GraphML file
               (``atomic_write`` lays a tmp file beside the target and
               renames it into place — readers either see the previous
               file in full or the new file in full, never a torn write).
            2. ``set_all_update_flags`` flips every process's
               ``storage_updated`` flag (including the writer's own).
            3. Immediately reset the writer's own flag to ``False`` so
               the next call to ``_get_graph`` does not trigger a
               self-reload of the data this process just wrote.
        Reader side (any method that goes through ``_get_graph``):
            1. Inside ``_storage_lock``, observe
               ``storage_updated.value is True``.
            2. **Fully reload** ``self._graph`` from disk via
               ``load_nx_graph``. networkx GraphML has no incremental
               sync API, so the entire file is re-parsed.
            3. Reset the reader's own flag.

    Lock scope:
        ``_storage_lock`` is a per-``(namespace, workspace)`` keyed lock
        spanning both intra-process coroutines and inter-process workers.
        It wraps only the *reload* and *commit* critical sections, not
        every ``graph.xxx`` call. Operating on ``graph`` outside the lock
        is safe today *because of invariant (3)* — if either premise is
        ever broken (e.g. ``graph.xxx`` is moved to a thread pool, or
        networkx is swapped for an async graph library), the lock scope
        must be widened to cover the mutation/read itself.

    Implementation differences from ``NanoVectorDBStorage`` (same design,
    different surface):
        * No ``client_storage`` property — there is no equivalent live
          reference being exposed to callers, so NanoVectorDB's
          "do-not-retain-across-await" caveat does not apply here.
        * ``write_nx_graph`` passes the tmp path directly to
          ``nx.write_graphml``, so the writer needs no equivalent of
          NanoVectorDB's "temporarily reassign ``storage_file``" trick.
        * Mutation surface is finer-grained (``upsert_node`` /
          ``upsert_edge`` / ``upsert_nodes_batch`` /
          ``upsert_edges_batch`` / ``delete_node`` / ``remove_nodes`` /
          ``remove_edges``); each goes through ``_get_graph`` once and
          then operates synchronously on ``self._graph``.

    Non-pipeline write paths:
        The pipeline's ``busy`` gate serializes mutation calls reached
        through the document ingestion and purge flows. The following
        entry points are **not** serialized by the pipeline gate and
        must be guarded externally:
            * ``drop`` — currently gated by the API layer (the
              ``/documents/clear`` endpoint takes the pipeline busy
              reservation before invoking it).
            * ``delete_node`` / ``remove_nodes`` / ``remove_edges`` /
              ``upsert_node`` / ``upsert_edge`` when invoked from
              ``utils_graph.py`` admin flows (``adelete_by_entity`` /
              ``adelete_by_relation`` / entity-edit flows). These flows
              are currently not exposed in the WebUI; any future caller
              must arrange single-writer serialization the same way the
              pipeline does.
    """

    # ==================== 静态工具方法（GraphML 文件读写） ====================
    # 【什么是 @staticmethod（静态方法）？】
    # 静态方法属于类本身，而不是某个具体对象。
    # 调用时不需要 self 参数，可以用 类名.方法名() 直接调用。
    # 这里用它封装"读文件""写文件"这两个与具体对象无关的纯工具操作。
    @staticmethod
    def load_nx_graph(file_name) -> nx.Graph:
        """从 GraphML 文件加载图到内存

        参数:
            file_name: GraphML 文件的完整路径

        返回:
            nx.Graph: 加载成功的图对象；文件不存在则返回 None
        """
        # 先检查文件是否存在（避免读取不存在的文件报错）
        if os.path.exists(file_name):
            # 用 NetworkX 读取 GraphML 文件，返回图对象
            return nx.read_graphml(file_name)
        # 文件不存在，返回 None（调用方会创建空图）
        return None

    @staticmethod
    def write_nx_graph(graph: nx.Graph, file_name, workspace="_"):
        """将内存中的图原子写入 GraphML 文件

        【什么是原子写入（atomic write）？】
        原子写入保证"要么完整写入，要么完全不写"：
        先写到临时文件，成功后再改名为目标文件。
        这样即使写入中途程序崩溃，也不会留下损坏的半截文件。

        参数:
            graph: 要保存的图对象
            file_name: 目标 GraphML 文件路径
            workspace: 工作空间名（仅用于日志标识）
        """
        # 记录日志：当前图有多少节点和边
        logger.info(
            f"[{workspace}] Writing graph with {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )
        # 原子写入：把图序列化到临时文件，再安全地替换目标文件
        # lambda tmp: ... 是一个匿名函数，接收临时文件路径 tmp 作为参数
        atomic_write(
            file_name,
            lambda tmp: nx.write_graphml(graph, tmp),
            workspace,
        )

    def __post_init__(self):
        """数据类初始化后的设置（构造文件路径并加载初始图）

        【什么是 __post_init__？】
        这是 dataclass 的特殊方法，在自动生成的 __init__ 之后调用，
        用于执行额外的初始化逻辑（如构造路径、加载数据）。
        """
        # 验证工作空间名，防止路径穿越攻击（如 workspace="../../etc"）
        validate_workspace(self.workspace)
        working_dir = self.global_config["working_dir"]  # 获取工作目录
        if self.workspace:
            # 有工作空间：将工作空间加入路径（实现数据隔离）
            workspace_dir = os.path.join(working_dir, self.workspace)
        else:
            # 无工作空间：直接使用工作目录
            workspace_dir = working_dir
            self.workspace = ""

        # 创建目录（exist_ok=True 表示已存在也不报错）
        os.makedirs(workspace_dir, exist_ok=True)
        # 构造 GraphML 文件路径，如 graph_chunk_entity_relation.graphml
        self._graphml_xml_file = os.path.join(
            workspace_dir, f"graph_{self.namespace}.graphml"
        )
        # 以下三个属性稍后在 initialize 中真正初始化
        self._storage_lock = None      # 存储锁
        self.storage_updated = None    # 跨进程更新标志
        self._graph = None             # 内存中的图对象

        # 清理可能遗留的孤儿临时文件（上次崩溃可能留下）
        reap_orphan_tmp_files(self._graphml_xml_file, workspace=self.workspace or "_")

        # 加载初始图：尝试从磁盘读取已有的 GraphML 文件
        preloaded_graph = NetworkXStorage.load_nx_graph(self._graphml_xml_file)
        if preloaded_graph is not None:
            # 文件存在，记录加载了多少节点和边
            logger.info(
                f"[{self.workspace}] Loaded graph from {self._graphml_xml_file} with {preloaded_graph.number_of_nodes()} nodes, {preloaded_graph.number_of_edges()} edges"
            )
        else:
            # 文件不存在，记录将创建新的空图
            logger.info(
                f"[{self.workspace}] Created new empty graph file: {self._graphml_xml_file}"
            )
        # 如果加载到图就用它，否则创建一个空图（nx.Graph()）
        self._graph = preloaded_graph or nx.Graph()

    async def initialize(self):
        """初始化存储：获取跨进程同步所需的更新标志和存储锁

        【作用】
        这个方法在对象创建后、使用前调用，
        准备好跨进程通信需要的两个工具：
        1. 更新标志（storage_updated）：用于感知其他进程是否修改了数据
        2. 存储锁（_storage_lock）：用于保护"重载"和"提交"操作
        """
        # 获取更新标志（其他进程提交数据后会把它设为 True）
        self.storage_updated = await get_update_flag(
            self.namespace, workspace=self.workspace
        )
        # 获取存储锁（供其他方法在重载/提交时使用）
        self._storage_lock = get_namespace_lock(
            self.namespace, workspace=self.workspace
        )

    async def _get_graph(self):
        """返回内存中的图对象，必要时从磁盘重新加载

        【这是跨进程同步的核心！】
        所有公开方法都通过这个方法获取 self._graph，
        它是唯一会"切换到更新磁盘快照"的地方。

        【工作原理（读者重载逻辑）】
        当另一个进程提交了数据（通过 index_done_callback），
        并翻转了本进程的 storage_updated 标志后，
        下一次调用这里就会重新解析整个 GraphML 文件，
        重建 self._graph，从而看到最新数据。

        【为什么是全量重载？】
        因为 NetworkX 没有增量同步 API，
        只能重新解析整个文件。

        【为什么写入进程不会触发重载？】
        在"单写入者"约定下，写入进程在每次 index_done_callback
        结尾会重置自己的标志，所以重载分支只对读者进程生效。

        【为什么要加锁？】
        _storage_lock 保护"检查+重载"过程：
        (a) 让同进程内的多个协程不会同时重载
        (b) 与 index_done_callback 互斥，避免读到写了一半的文件

        返回:
            nx.Graph: 最新的图对象
        """
        # 在锁保护下执行"检查是否需要重载"
        async with self._storage_lock:
            # 检查更新标志：True 表示其他进程修改了数据
            if self.storage_updated.value:
                logger.info(
                    f"[{self.workspace}] Process {os.getpid()} reloading graph {self._graphml_xml_file} due to modifications by another process"
                )
                # 从磁盘重新加载图（加载失败则用空图）
                self._graph = (
                    NetworkXStorage.load_nx_graph(self._graphml_xml_file) or nx.Graph()
                )
                # 重置更新标志（表示已同步到最新）
                self.storage_updated.value = False

            # 返回当前图对象
            return self._graph

    # ==================== 节点/边查询方法 ====================
    # 【说明】以下方法都是"只读"操作，
    # 它们先通过 _get_graph() 拿到最新图，再调用 NetworkX 的查询接口。
    # 因为 NetworkX 操作是同步的（不会被其他协程打断），
    # 所以这些查询不需要额外加锁。
    async def has_node(self, node_id: str) -> bool:
        """检查图中是否存在指定节点

        参数:
            node_id: 节点 ID（通常是实体名）

        返回:
            bool: 存在返回 True，否则 False
        """
        graph = await self._get_graph()  # 获取最新图
        return graph.has_node(node_id)   # NetworkX 内置的节点存在性检查

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """检查两个节点之间是否存在边（关系）

        参数:
            source_node_id: 源节点 ID
            target_node_id: 目标节点 ID

        返回:
            bool: 存在边返回 True，否则 False
        """
        graph = await self._get_graph()
        return graph.has_edge(source_node_id, target_node_id)

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """获取节点的属性数据

        参数:
            node_id: 节点 ID

        返回:
            dict | None: 节点属性字典（如描述、类型、来源等），不存在返回 None
        """
        graph = await self._get_graph()
        # graph.nodes 是一个类字典结构，.get() 不存在时返回 None
        return graph.nodes.get(node_id)

    async def node_degree(self, node_id: str) -> int:
        """获取节点的度（与之相连的边的数量）

        【什么是度（degree）？】
        度表示一个节点连接了多少条边。
        度越高，说明这个实体与其他实体的关联越多，越重要。

        参数:
            node_id: 节点 ID

        返回:
            int: 节点的度；节点不存在返回 0
        """
        graph = await self._get_graph()
        if graph.has_node(node_id):
            return graph.degree(node_id)  # 返回连接该节点的边数
        return 0  # 节点不存在，度为 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """获取一条边的重要性（用两端节点的度之和衡量）

        【设计思路】
        一条边连接的两个节点各自有多少连接，
        加起来越大，说明这条边所处的"知识区域"越丰富，越重要。

        参数:
            src_id: 源节点 ID
            tgt_id: 目标节点 ID

        返回:
            int: 两端节点的度之和
        """
        graph = await self._get_graph()
        # 源节点的度（不存在则为 0）
        src_degree = graph.degree(src_id) if graph.has_node(src_id) else 0
        # 目标节点的度（不存在则为 0）
        tgt_degree = graph.degree(tgt_id) if graph.has_node(tgt_id) else 0
        # 返回两者之和
        return src_degree + tgt_degree

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """获取两个节点之间边的属性数据

        参数:
            source_node_id: 源节点 ID
            target_node_id: 目标节点 ID

        返回:
            dict | None: 边的属性字典（如关系描述、关键词、权重等），不存在返回 None
        """
        graph = await self._get_graph()
        # 用 (源, 目标) 元组作为键查询边属性
        return graph.edges.get((source_node_id, target_node_id))

    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """获取某个节点连接的所有边

        参数:
            source_node_id: 节点 ID

        返回:
            list | None: 边列表，每条边是 (节点1, 节点2) 元组；节点不存在返回 None
        """
        graph = await self._get_graph()
        if graph.has_node(source_node_id):
            # graph.edges(节点) 返回与该节点相连的所有边
            return list(graph.edges(source_node_id))
        return None  # 节点不存在

    # ==================== 节点/边修改方法（写入操作） ====================
    # 【重要：持久化是延迟的！】
    # 以下所有修改方法都只改动内存中的图，
    # 不会立即写入磁盘。要让其他进程看到、以及永久保存，
    # 需要随后调用 index_done_callback（管道在一批文档处理完后会自动调用）。
    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """插入或更新单个节点（持久化延迟）

        【什么是 upsert？】
        upsert = update + insert。
        节点已存在就更新其属性，不存在就新建。
        NetworkX 的 add_node 天然具备这个语义。

        参数:
            node_id: 节点 ID
            node_data: 节点属性字典（如 entity_type、description 等）
        """
        graph = await self._get_graph()  # 获取最新图
        # **node_data 是"解包"：把字典展开为关键字参数传给 add_node
        graph.add_node(node_id, **node_data)

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """插入或更新单条边（持久化延迟）

        参数:
            source_node_id: 源节点 ID
            target_node_id: 目标节点 ID
            edge_data: 边属性字典（如 description、keywords、weight 等）
        """
        graph = await self._get_graph()
        # 添加一条从源到目标的边，并设置属性
        graph.add_edge(source_node_id, target_node_id, **edge_data)

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """批量插入/更新多个节点（一次调用完成）

        【为什么要批量方法？】
        大量导入时，批量比循环调用 upsert_node() 快得多，
        因为避免了每次调用的异步事件循环开销。

        参数:
            nodes: (节点ID, 节点属性字典) 元组的列表
        """
        graph = await self._get_graph()  # 只获取一次图
        # 遍历列表，逐个添加节点
        for node_id, node_data in nodes:
            graph.add_node(node_id, **node_data)

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """批量检查多个节点是否存在

        参数:
            node_ids: 要检查的节点 ID 列表

        返回:
            set: 确实存在于图中的节点 ID 集合
        """
        graph = await self._get_graph()
        # 集合推导式：筛选出存在的节点
        return {nid for nid in node_ids if graph.has_node(nid)}

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """批量插入/更新多条边（一次调用完成）

        参数:
            edges: (源ID, 目标ID, 边属性字典) 元组的列表
        """
        graph = await self._get_graph()  # 只获取一次图
        # 遍历列表，逐个添加边
        for src, tgt, edge_data in edges:
            graph.add_edge(src, tgt, **edge_data)

    async def delete_node(self, node_id: str) -> None:
        """从图中删除单个节点（持久化延迟）

        【注意】删除节点会同时删除与它相连的所有边。

        参数:
            node_id: 要删除的节点 ID
        """
        graph = await self._get_graph()
        if graph.has_node(node_id):
            graph.remove_node(node_id)  # 删除节点及其所有边
            logger.debug(f"[{self.workspace}] Node {node_id} deleted from the graph")
        else:
            # 节点不存在，记录警告日志
            logger.warning(
                f"[{self.workspace}] Node {node_id} not found in the graph for deletion"
            )

    async def remove_nodes(self, nodes: list[str]):
        """批量删除多个节点

        参数:
            nodes: 要删除的节点 ID 列表
        """
        graph = await self._get_graph()
        # 逐个检查并删除（只删存在的节点）
        for node in nodes:
            if graph.has_node(node):
                graph.remove_node(node)

    async def remove_edges(self, edges: list[tuple[str, str]]):
        """批量删除多条边

        参数:
            edges: 要删除的边列表，每条边是 (源, 目标) 元组
        """
        graph = await self._get_graph()
        for source, target in edges:
            if graph.has_edge(source, target):
                graph.remove_edge(source, target)

    # ==================== 标签查询与搜索方法 ====================
    # 【说明】以下方法用于 WebUI 的实体搜索和下拉提示，
    # "标签"就是节点 ID（实体名）。
    async def get_all_labels(self) -> list[str]:
        """获取图中所有节点标签（实体名）

        返回:
            list: 按字母顺序排序的标签列表
        """
        graph = await self._get_graph()
        labels = set()  # 用集合自动去重
        # 遍历所有节点，把节点 ID 作为标签加入集合
        for node in graph.nodes():
            labels.add(str(node))

        # 排序后返回列表
        return sorted(list(labels))

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """按节点度获取热门标签（连接最多的实体）

        【设计思路】
        度越高的实体越重要，优先展示给用户。

        参数:
            limit: 最多返回的标签数量

        返回:
            list: 按度降序排列的标签列表
        """
        graph = await self._get_graph()

        # 获取所有节点的度，并按度降序排序
        degrees = dict(graph.degree())  # {节点: 度} 字典
        # sorted 按度（x[1]）降序排列
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)

        # 取前 limit 个节点的标签
        popular_labels = [str(node) for node, _ in sorted_nodes[:limit]]

        logger.debug(
            f"[{self.workspace}] Retrieved {len(popular_labels)} popular labels (limit: {limit})"
        )

        return popular_labels

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """模糊搜索标签（实体名）

        【什么是模糊匹配？】
        不要求完全一样，只要"包含"查询词就算匹配，
        并按相关度打分排序（完全匹配 > 前缀匹配 > 包含匹配）。

        参数:
            query: 搜索关键词
            limit: 最多返回的结果数

        返回:
            list: 按相关度排序的匹配标签列表
        """
        graph = await self._get_graph()
        # 转为小写并去除首尾空格（忽略大小写）
        query_lower = query.lower().strip()

        # 空查询直接返回空列表
        if not query_lower:
            return []

        # 收集匹配的节点及其相关度分数
        matches = []
        for node in graph.nodes():
            node_str = str(node)
            node_lower = node_str.lower()

            # 不包含查询词，跳过
            if query_lower not in node_lower:
                continue

            # 计算相关度分数
            # 完全匹配：最高分
            if node_lower == query_lower:
                score = 1000
            # 前缀匹配：高分
            elif node_lower.startswith(query_lower):
                score = 500
            # 包含匹配：基础分，字符串越短分越高
            else:
                # 越短的字符串越相关
                score = 100 - len(node_str)
                # 词边界匹配（空格或下划线后跟查询词）额外加分
                if f" {query_lower}" in node_lower or f"_{query_lower}" in node_lower:
                    score += 50

            matches.append((node_str, score))

        # 按分数降序、再按字母顺序排序
        # -x[1] 表示分数降序，x[0] 表示名称升序
        matches.sort(key=lambda x: (-x[1], x[0]))

        # 取前 limit 个结果
        search_results = [match[0] for match in matches[:limit]]

        logger.debug(
            f"[{self.workspace}] Search query '{query}' returned {len(search_results)} results (limit: {limit})"
        )

        return search_results

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """检索以指定节点为中心的连通子图（WebUI 图谱可视化的数据源）

        【这个方法做什么？】
        当用户在 WebUI 中点击某个实体时，
        这个方法会找出该实体周围的"知识网络"（邻居、邻居的邻居...），
        返回一个子图用于可视化展示。

        【两种模式】
        1. node_label == "*"：返回全图中最重要的 max_nodes 个节点
        2. 指定实体名：用广度优先搜索（BFS）找出该实体周围的节点

        参数:
            node_label: 起始节点的标签，"*" 表示所有节点
            max_depth: 子图的最大深度（从起点走几步），默认 3
            max_nodes: BFS 最多返回的节点数，默认 1000

        返回:
            KnowledgeGraph: 包含节点和边的子图对象，
            is_truncated 标志表示是否因 max_nodes 限制被截断
        """
        # 如果没提供 max_nodes，从全局配置读取（默认 1000）
        if max_nodes is None:
            max_nodes = self.global_config.get("max_graph_nodes", 1000)
        else:
            # 限制 max_nodes 不超过全局配置的上限
            max_nodes = min(max_nodes, self.global_config.get("max_graph_nodes", 1000))

        graph = await self._get_graph()  # 获取最新图

        result = KnowledgeGraph()  # 创建空的返回结果对象

        # ---------- 模式一："*" 表示获取全图最重要的节点 ----------
        if node_label == "*":
            # 获取所有节点的度
            degrees = dict(graph.degree())
            # 按度降序排序，取前 max_nodes 个
            sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)

            # 检查是否被截断（节点总数超过上限）
            if len(sorted_nodes) > max_nodes:
                result.is_truncated = True
                logger.info(
                    f"[{self.workspace}] Graph truncated: {len(sorted_nodes)} nodes found, limited to {max_nodes}"
                )

            # 取出度最高的 max_nodes 个节点
            limited_nodes = [node for node, _ in sorted_nodes[:max_nodes]]
            # 用这些节点创建子图
            subgraph = graph.subgraph(limited_nodes)
        else:
            # ---------- 模式二：以指定节点为中心做 BFS ----------
            # 检查起始节点是否存在
            if node_label not in graph:
                logger.warning(
                    f"[{self.workspace}] Node {node_label} not found in the graph"
                )
                return KnowledgeGraph()  # 返回空图

            # 【广度优先搜索（BFS）】
            # BFS 像"水波纹"一样一层层向外扩散：
            # 第0层=起点，第1层=起点的邻居，第2层=邻居的邻居...
            # 这里还加了"度优先"：同一层中度高的节点先处理
            bfs_nodes = []       # 收集搜索到的节点
            visited = set()      # 记录已访问的节点（避免重复）
            # 队列中存储 (节点, 深度, 度) 三元组，从起点开始
            queue = deque([(node_label, 0, graph.degree(node_label))])

            # 标记是否因深度限制而有未探索的邻居
            has_unexplored_neighbors = False

            # 改进的广度优先搜索（带度优先）
            while queue and len(bfs_nodes) < max_nodes:
                # 获取队列首个节点的当前深度
                current_depth = queue[0][1]

                # 收集当前深度的所有节点（同一层）
                current_level_nodes = []
                while queue and queue[0][1] == current_depth:
                    current_level_nodes.append(queue.popleft())  # 从队首弹出

                # 当前层的节点按度降序排序（重要的先处理）
                current_level_nodes.sort(key=lambda x: x[2], reverse=True)

                # 按度的顺序处理当前层的所有节点
                for current_node, depth, degree in current_level_nodes:
                    if current_node not in visited:
                        visited.add(current_node)       # 标记为已访问
                        bfs_nodes.append(current_node)  # 加入结果

                        # 只有未达到最大深度时才探索邻居
                        if depth < max_depth:
                            # 获取邻居节点
                            neighbors = list(graph.neighbors(current_node))
                            # 过滤掉已访问的邻居
                            unvisited_neighbors = [
                                n for n in neighbors if n not in visited
                            ]
                            # 把邻居加入队列，深度+1，并记录其度
                            for neighbor in unvisited_neighbors:
                                neighbor_degree = graph.degree(neighbor)
                                queue.append((neighbor, depth + 1, neighbor_degree))
                        else:
                            # 已达最大深度，检查是否有未探索的邻居
                            neighbors = list(graph.neighbors(current_node))
                            unvisited_neighbors = [
                                n for n in neighbors if n not in visited
                            ]
                            if unvisited_neighbors:
                                has_unexplored_neighbors = True

                    # 检查是否已达到最大节点数
                    if len(bfs_nodes) >= max_nodes:
                        break

            # 检查图是否被截断（因 max_nodes 或深度限制）
            if (queue and len(bfs_nodes) >= max_nodes) or has_unexplored_neighbors:
                if len(bfs_nodes) >= max_nodes:
                    result.is_truncated = True
                    logger.info(
                        f"[{self.workspace}] Graph truncated: max_nodes limit {max_nodes} reached"
                    )
                else:
                    logger.info(
                        f"[{self.workspace}] Graph truncated: found {len(bfs_nodes)} nodes within max_depth {max_depth}"
                    )

            # 用 BFS 发现的节点创建子图
            subgraph = graph.subgraph(bfs_nodes)

        # ---------- 将子图的节点加入返回结果 ----------
        seen_nodes = set()   # 记录已处理的节点（去重）
        seen_edges = set()   # 记录已处理的边（去重）
        for node in subgraph.nodes():
            # 跳过已处理的节点
            if str(node) in seen_nodes:
                continue

            node_data = dict(subgraph.nodes[node])  # 获取节点属性
            # 获取 entity_type 作为标签
            labels = []
            if "entity_type" in node_data:
                # entity_type 可能是列表或单个值，统一处理
                if isinstance(node_data["entity_type"], list):
                    labels.extend(node_data["entity_type"])
                else:
                    labels.append(node_data["entity_type"])

            # 创建节点属性字典（浅拷贝）
            node_properties = {k: v for k, v in node_data.items()}

            # 创建知识图谱节点对象并加入结果
            result.nodes.append(
                KnowledgeGraphNode(
                    id=str(node), labels=[str(node)], properties=node_properties
                )
            )
            seen_nodes.add(str(node))

        # ---------- 将子图的边加入返回结果 ----------
        for edge in subgraph.edges():
            source, target = edge
            # 保证无向图的边 ID 唯一（按字典序排列两端）
            if str(source) > str(target):
                source, target = target, source
            edge_id = f"{source}-{target}"  # 构造唯一的边 ID
            # 跳过已处理的边
            if edge_id in seen_edges:
                continue

            edge_data = dict(subgraph.edges[edge])  # 获取边属性

            # 创建知识图谱边对象并加入结果
            result.edges.append(
                KnowledgeGraphEdge(
                    id=edge_id,
                    type="DIRECTED",
                    source=str(source),
                    target=str(target),
                    properties=edge_data,
                )
            )
            seen_edges.add(edge_id)

        # 记录查询结果日志
        logger.info(
            f"[{self.workspace}] Subgraph query successful | Node count: {len(result.nodes)} | Edge count: {len(result.edges)}"
        )
        return result

    async def get_all_nodes(self) -> list[dict]:
        """获取图中所有节点

        返回:
            list: 所有节点的列表，每个节点是其属性字典（含 id）
        """
        graph = await self._get_graph()
        all_nodes = []
        # data=True 表示同时返回节点属性
        for node_id, node_data in graph.nodes(data=True):
            node_data_with_id = node_data.copy()  # 复制属性避免修改原图
            node_data_with_id["id"] = node_id     # 加入 id 字段
            all_nodes.append(node_data_with_id)
        return all_nodes

    async def get_all_edges(self) -> list[dict]:
        """获取图中所有边

        返回:
            list: 所有边的列表，每条边是其属性字典（含 source 和 target）
        """
        graph = await self._get_graph()
        all_edges = []
        # data=True 表示同时返回边属性，u/v 是两端节点
        for u, v, edge_data in graph.edges(data=True):
            edge_data_with_nodes = edge_data.copy()  # 复制属性避免修改原图
            edge_data_with_nodes["source"] = u       # 加入源节点
            edge_data_with_nodes["target"] = v       # 加入目标节点
            all_edges.append(edge_data_with_nodes)
        return all_edges

    # ==================== 持久化与清理 ====================
    async def index_done_callback(self) -> bool:
        """将内存中的图提交到磁盘，并通知其他进程

        【这是写入者的"提交点"！】
        在跨进程同步协议中，这个方法有两个作用（按顺序）：
        1. 原子写入 GraphML 文件（把内存图保存到磁盘）
        2. 设置所有进程的更新标志，然后立即重置自己的标志
           （避免写入者下次调用 _get_graph 时重载自己刚写的数据）

        【为什么分两个锁块？（敌意设计，不要合并）】
        - 第一个 async with：防御性检查。在单写入者约定下，
          写入者的 storage_updated 永远是 False，所以这个分支在生产中不会执行。
          保留它是为了未来万一出现第二个写入者时，不会丢失写入。
        - 第二个 async with：真正的保存 + 通知。

        返回:
            bool: 成功返回 True；发现被其他进程更新返回 False
        """
        # 第一个锁块：检查是否被其他进程更新（防御性分支）
        async with self._storage_lock:
            if self.storage_updated.value:
                # 其他进程更新了存储，重载数据而不是保存
                logger.info(
                    f"[{self.workspace}] Graph was updated by another process, reloading..."
                )
                self._graph = (
                    NetworkXStorage.load_nx_graph(self._graphml_xml_file) or nx.Graph()
                )
                # 重置更新标志
                self.storage_updated.value = False
                return False  # 返回失败（未保存）

        # 第二个锁块：执行真正的持久化
        async with self._storage_lock:
            try:
                # 将图保存到磁盘（原子写入）
                NetworkXStorage.write_nx_graph(
                    self._graph, self._graphml_xml_file, self.workspace
                )
                # 通知其他进程数据已更新
                await set_all_update_flags(self.namespace, workspace=self.workspace)
                # 重置自己的更新标志，避免自我重载
                self.storage_updated.value = False
                return True  # 返回成功
            except Exception as e:
                # 报错而不是吞掉：_insert_done 只能通过异常检测失败，
                # 如果吞掉保存错误，文档会被标记为已处理但图未持久化。
                logger.error(f"[{self.workspace}] Error saving graph: {e}")
                raise  # 重新抛出异常

        return True

    async def drop(self) -> dict[str, str]:
        """删除所有图数据并重新初始化为空图

        【危险操作！】
        这个方法会：
        1. 删除图存储文件（如果存在）
        2. 将图重置为空的 nx.Graph()
        3. 设置更新标志通知其他进程
        4. 更改立即持久化到磁盘

        【调用约定】
        drop 是破坏性操作，本类不会对其做串行化保护。
        调用方必须持有管道 busy 预留（/documents/clear 端点会这样做），
        否则与运行中的文档管道并发会丢失数据。

        返回:
            dict[str, str]: 操作状态和消息
            - 成功: {"status": "success", "message": "data dropped"}
            - 失败: {"status": "error", "message": "<错误详情>"}
        """
        try:
            async with self._storage_lock:
                # 删除 GraphML 文件（如果存在）
                if os.path.exists(self._graphml_xml_file):
                    os.remove(self._graphml_xml_file)
                # 重置为空图
                self._graph = nx.Graph()
                # 通知其他进程数据已更新
                await set_all_update_flags(self.namespace, workspace=self.workspace)
                # 重置自己的更新标志，避免自我重载
                self.storage_updated.value = False
                logger.info(
                    f"[{self.workspace}] Process {os.getpid()} drop graph file:{self._graphml_xml_file}"
                )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping graph file:{self._graphml_xml_file}: {e}"
            )
            return {"status": "error", "message": str(e)}
