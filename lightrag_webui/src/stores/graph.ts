/**
 * 图谱状态管理 —— 知识图谱可视化的核心状态
 *
 * 【文件作用】
 * 本文件管理知识图谱可视化所需的所有状态：
 * - RawGraph: 原始图数据（节点和边的数组）
 * - 图搜索索引（MiniSearch 全文搜索）
 * - 布局管理（ForceAtlas2 力导向布局）
 * - 选中状态（选中的节点/边）
 *
 * 【什么是图可视化？】
 * 知识图谱由节点（实体）和边（关系）组成。
 * 可视化就是把这些节点和边画在屏幕上，
 * 让用户可以直观地看到知识之间的联系。
 *
 * 【graphology 是什么？】
 * graphology 是一个 JavaScript 图数据结构库，
 * 用于存储和操作图（节点 + 边）。
 *
 * 【MiniSearch 是什么？】
 * MiniSearch 是一个轻量级的全文搜索库，
 * 用于在图谱中快速搜索节点。
 */

// ==================== 导入依赖 ====================
import { create } from 'zustand'  // Zustand 状态管理
import { createSelectors } from '@/lib/utils'  // 选择器工具
import { DirectedGraph } from 'graphology'  // 有向图数据结构
import MiniSearch from 'minisearch'  // 全文搜索库
import { resolveNodeColor, DEFAULT_NODE_COLOR } from '@/utils/graphColor'  // 节点颜色

// ==================== 布局管理接口 ====================
// 布局监督器句柄：用于终止正在运行的布局算法
// 当启动新布局时，需要先终止旧布局
export interface LayoutSupervisorHandle {
  kill: () => void  // 终止布局
}

// 创建带原因的错误对象（用于错误链）
const createErrorWithCause = (message: string, cause: unknown): Error => {
  const error = new Error(message) as Error & { cause?: unknown }
  error.cause = cause  // 附加原始错误作为原因
  return error
}

// ==================== 原始图数据类型 ====================

// 原始节点类型（从后端 API 获取的节点数据）
export type RawNodeType = {
  // 对于 NetworkX: id 与 properties['entity_id'] 相同
  // 对于 Neo4j: id 是每个节点的唯一标识符
  id: string                    // 节点 ID
  labels: string[]              // 节点标签（实体类型）
  properties: Record<string, any>  // 节点属性（名称、描述等）

  size: number    // 节点大小（通常基于度数）
  x: number       // X 坐标（布局算法计算）
  y: number       // Y 坐标（布局算法计算）
  color: string   // 节点颜色（基于标签）

  degree: number  // 度数（连接的边数）
}

// 原始边类型（从后端 API 获取的边数据）
export type RawEdgeType = {
  // 对于 NetworkX: id 是 "source-target" 格式
  // 对于 Neo4j: id 是每个边的唯一标识符
  id: string                    // 边 ID
  source: string                // 起始节点 ID
  target: string                // 目标节点 ID
  type?: string                 // 关系类型
  properties: Record<string, any>  // 边属性（描述等）
  // dynamicId: sigmaGraph 的键（用于动态更新）
  dynamicId: string
}

/**
 * 边更新跟踪接口
 * 当节点 ID 变化时，需要更新相关的边
 */
interface EdgeToUpdate {
  originalDynamicId: string  // 原始动态 ID
  newEdgeId: string          // 新边 ID
  edgeIndex: number          // 边在数组中的索引
}

// ==================== 原始图类 ====================

/**
 * RawGraph - 原始图数据结构
 *
 * 【作用】
 * 存储从后端获取的原始图数据（节点和边的数组），
 * 并提供快速的查找索引。
 *
 * 【为什么需要索引映射？】
 * 如果每次查找节点都要遍历整个数组，效率很低（O(n)）。
 * 使用映射表（nodeIdMap），可以直接通过 ID 找到索引（O(1)）。
 */
export class RawGraph {
  nodes: RawNodeType[] = []  // 所有节点
  edges: RawEdgeType[] = []  // 所有边
  // nodeIdMap: 节点 ID → nodes 数组索引的映射（SigmaGraph 以 nodeId 为键）
  nodeIdMap: Record<string, number> = {}
  // edgeIdMap: 边 ID → edges 数组索引的映射
  edgeIdMap: Record<string, number> = {}
  // edgeDynamicIdMap: 边动态 ID → edges 数组索引的映射（SigmaGraph 以 DynamicId 为键）
  edgeDynamicIdMap: Record<string, number> = {}

  /**
   * 根据节点 ID 获取节点
   * @param nodeId 节点 ID
   * @returns 节点对象，不存在时返回 undefined
   */
  getNode = (nodeId: string) => {
    const nodeIndex = this.nodeIdMap[nodeId]  // 从映射表查找索引
    if (nodeIndex !== undefined) {
      return this.nodes[nodeIndex]  // 通过索引获取节点
    }
    return undefined
  }

  /**
   * 根据边 ID 获取边
   * @param edgeId 边 ID
   * @param dynamicId 是否使用动态 ID 查找（默认 true）
   * @returns 边对象，不存在时返回 undefined
   */
  getEdge = (edgeId: string, dynamicId: boolean = true) => {
    // 根据参数选择使用哪个映射表
    const edgeIndex = dynamicId ? this.edgeDynamicIdMap[edgeId] : this.edgeIdMap[edgeId]
    if (edgeIndex !== undefined) {
      return this.edges[edgeIndex]
    }
    return undefined
  }

  buildDynamicMap = () => {
    // Null-prototype: dynamic ids are graph-generated, but keep this consistent
    // with the null-proto node/edge id maps so a missing-key lookup never
    // returns an inherited Object.prototype member.
    this.edgeDynamicIdMap = Object.create(null) as Record<string, number>
    for (let i = 0; i < this.edges.length; i++) {
      const edge = this.edges[i]
      this.edgeDynamicIdMap[edge.dynamicId] = i
    }
  }
}

interface GraphState {
  selectedNode: string | null
  focusedNode: string | null
  selectedEdge: string | null
  focusedEdge: string | null

  rawGraph: RawGraph | null
  sigmaGraph: DirectedGraph | null
  sigmaInstance: any | null

  // Reactive node/edge counts. The sigma graph is mutated in place by
  // expand/prune (no setSigmaGraph, no version bump), so `sigmaGraph.order` /
  // `.size` are NOT reactive in React. These mirror them and are the single
  // source of truth for: the status bar (SettingsDisplay) and the edge-count
  // adaptive behavior (curved vs straight edges, edge-event gating). Kept as a
  // store invariant — see setSigmaGraph/reset/setGraphCounts.
  graphNodeCount: number
  graphEdgeCount: number

  searchEngine: MiniSearch | null

  moveToSelectedNode: boolean
  isFetching: boolean
  graphIsEmpty: boolean
  lastSuccessfulQueryLabel: string

  typeColorMap: Map<string, string>

  // Global flags to track data fetching attempts
  graphDataFetchAttempted: boolean
  labelsFetchAttempted: boolean

  setSigmaInstance: (instance: any) => void
  setSelectedNode: (nodeId: string | null, moveToSelectedNode?: boolean) => void
  setFocusedNode: (nodeId: string | null) => void
  setSelectedEdge: (edgeId: string | null) => void
  setFocusedEdge: (edgeId: string | null) => void
  clearSelection: () => void
  reset: () => void

  setMoveToSelectedNode: (moveToSelectedNode: boolean) => void
  setGraphIsEmpty: (isEmpty: boolean) => void
  setLastSuccessfulQueryLabel: (label: string) => void

  setRawGraph: (rawGraph: RawGraph | null) => void
  setSigmaGraph: (sigmaGraph: DirectedGraph | null) => void
  // Update the reactive node/edge counts together (one set call → one notify).
  // Call after in-place mutations (expand/prune) and to override the synthetic
  // empty placeholder graph back to 0/0.
  setGraphCounts: (nodeCount: number, edgeCount: number) => void
  setIsFetching: (isFetching: boolean) => void

  // True while a layout (sync or worker) is computing. Drives the loading
  // overlay so a layout click doesn't look like a frozen UI on large graphs.
  isLayoutComputing: boolean
  setIsLayoutComputing: (running: boolean) => void

  // Single-owner handle for the running worker-layout supervisor. Only ONE
  // layout may run at a time: the initial FA2 (GraphControl) and a manually
  // selected worker layout (LayoutsControl) both register here. Registering a
  // new owner (or null) kills the previous supervisor first, so two layouts
  // never mutate the same node coordinates concurrently (the tug-of-war/jitter
  // bug). Not reactive — consumers read it via getState().
  activeLayoutSupervisor: LayoutSupervisorHandle | null
  setActiveLayoutSupervisor: (next: LayoutSupervisorHandle | null) => void
  // Release `handle` ONLY if it still owns the shared slot (clears it, which
  // kills it); otherwise just kill `handle` directly because a newer layout
  // already took the slot. Collapses the "release-if-owner-else-kill" dance
  // that consumers (GraphControl, LayoutsControl) would otherwise each repeat.
  releaseLayoutSupervisor: (handle: LayoutSupervisorHandle | null) => void

  // Legend color mapping methods
  setTypeColorMap: (typeColorMap: Map<string, string>) => void

  // Search engine methods
  setSearchEngine: (engine: MiniSearch | null) => void
  resetSearchEngine: () => void

  // Methods to set global flags
  setGraphDataFetchAttempted: (attempted: boolean) => void
  setLabelsFetchAttempted: (attempted: boolean) => void

  // Event trigger methods for node operations
  triggerNodeExpand: (nodeId: string | null) => void
  triggerNodePrune: (nodeId: string | null) => void

  // Node operation state
  nodeToExpand: string | null
  nodeToPrune: string | null

  // Version counter to trigger data refresh
  graphDataVersion: number
  incrementGraphDataVersion: () => void

  // Methods for updating graph elements and UI state together
  updateNodeAndSelect: (nodeId: string, entityId: string, propertyName: string, newValue: string) => Promise<void>
  updateEdgeAndSelect: (edgeId: string, dynamicId: string, sourceId: string, targetId: string, propertyName: string, newValue: string) => Promise<void>
}

const useGraphStoreBase = create<GraphState>()((set, get) => ({
  selectedNode: null,
  focusedNode: null,
  selectedEdge: null,
  focusedEdge: null,

  moveToSelectedNode: false,
  isFetching: false,
  graphIsEmpty: false,
  lastSuccessfulQueryLabel: '', // Initialize as empty to ensure fetchAllDatabaseLabels runs on first query

  // Initialize global flags
  graphDataFetchAttempted: false,
  labelsFetchAttempted: false,

  rawGraph: null,
  sigmaGraph: null,
  sigmaInstance: null,

  graphNodeCount: 0,
  graphEdgeCount: 0,

  typeColorMap: new Map<string, string>(),

  searchEngine: null,

  setGraphIsEmpty: (isEmpty: boolean) => set({ graphIsEmpty: isEmpty }),
  setLastSuccessfulQueryLabel: (label: string) => set({ lastSuccessfulQueryLabel: label }),


  setIsFetching: (isFetching: boolean) => set({ isFetching }),

  isLayoutComputing: false,
  setIsLayoutComputing: (running: boolean) => set({ isLayoutComputing: running }),

  activeLayoutSupervisor: null,
  setActiveLayoutSupervisor: (next: LayoutSupervisorHandle | null) => {
    const prev = get().activeLayoutSupervisor
    if (prev && prev !== next) {
      try {
        prev.kill()
      } catch {
        /* worker already terminated */
      }
    }
    set({ activeLayoutSupervisor: next })
  },
  releaseLayoutSupervisor: (handle: LayoutSupervisorHandle | null) => {
    if (get().activeLayoutSupervisor === handle) {
      get().setActiveLayoutSupervisor(null) // clears the slot, killing `handle`
    } else {
      try {
        handle?.kill()
      } catch {
        /* worker already terminated */
      }
    }
  },

  setSelectedNode: (nodeId: string | null, moveToSelectedNode?: boolean) =>
    set({ selectedNode: nodeId, moveToSelectedNode }),
  setFocusedNode: (nodeId: string | null) => set({ focusedNode: nodeId }),
  setSelectedEdge: (edgeId: string | null) => set({ selectedEdge: edgeId }),
  setFocusedEdge: (edgeId: string | null) => set({ focusedEdge: edgeId }),
  clearSelection: () =>
    set({
      selectedNode: null,
      focusedNode: null,
      selectedEdge: null,
      focusedEdge: null
    }),
  reset: () => {
    set({
      selectedNode: null,
      focusedNode: null,
      selectedEdge: null,
      focusedEdge: null,
      rawGraph: null,
      sigmaGraph: null,  // to avoid other components from acccessing graph objects
      searchEngine: null,
      moveToSelectedNode: false,
      graphIsEmpty: false,
      graphNodeCount: 0,
      graphEdgeCount: 0
    });
  },

  setRawGraph: (rawGraph: RawGraph | null) =>
    set({
      rawGraph
    }),

  setSigmaGraph: (sigmaGraph: DirectedGraph | null) => {
    // Replace graph instance, no need to keep WebGL context. Sync the reactive
    // counts in the SAME set call so "graph" and "counts" are never observed out
    // of step (avoids GraphViewer briefly seeing a stale count and allocating an
    // edge picking buffer it must immediately rebuild away). The synthetic empty
    // placeholder graph carries a non-zero order/size but means "empty"; callers
    // override it back to 0/0 via setGraphCounts right after.
    set({
      sigmaGraph,
      graphNodeCount: sigmaGraph ? sigmaGraph.order : 0,
      graphEdgeCount: sigmaGraph ? sigmaGraph.size : 0
    });
  },

  setGraphCounts: (nodeCount: number, edgeCount: number) =>
    set({ graphNodeCount: nodeCount, graphEdgeCount: edgeCount }),

  setMoveToSelectedNode: (moveToSelectedNode?: boolean) => set({ moveToSelectedNode }),

  setSigmaInstance: (instance: any) => set({ sigmaInstance: instance }),

  setTypeColorMap: (typeColorMap: Map<string, string>) => set({ typeColorMap }),

  setSearchEngine: (engine: MiniSearch | null) => set({ searchEngine: engine }),
  resetSearchEngine: () => set({ searchEngine: null }),

  // Methods to set global flags
  setGraphDataFetchAttempted: (attempted: boolean) => set({ graphDataFetchAttempted: attempted }),
  setLabelsFetchAttempted: (attempted: boolean) => set({ labelsFetchAttempted: attempted }),

  // Node operation state
  nodeToExpand: null,
  nodeToPrune: null,

  // Event trigger methods for node operations
  triggerNodeExpand: (nodeId: string | null) => set({ nodeToExpand: nodeId }),
  triggerNodePrune: (nodeId: string | null) => set({ nodeToPrune: nodeId }),

  // Version counter implementation
  graphDataVersion: 0,
  incrementGraphDataVersion: () => set((state) => ({ graphDataVersion: state.graphDataVersion + 1 })),

  // Methods for updating graph elements and UI state together
  updateNodeAndSelect: async (nodeId: string, entityId: string, propertyName: string, newValue: string) => {
    // Get current state
    const state = get()
    const { sigmaGraph, rawGraph } = state

    // Validate graph state
    if (!sigmaGraph || !rawGraph || !sigmaGraph.hasNode(nodeId)) {
      return
    }

    try {
      const nodeAttributes = sigmaGraph.getNodeAttributes(nodeId)

      console.log('updateNodeAndSelect', nodeId, entityId, propertyName, newValue)

      // For entity_id changes (node renaming) with raw graph storage
      if ((nodeId === entityId) && (propertyName === 'entity_id')) {
        // Create new node with updated ID but same attributes
        sigmaGraph.addNode(newValue, { ...nodeAttributes, label: newValue })

        const edgesToUpdate: EdgeToUpdate[] = []

        // Process all edges connected to this node
        sigmaGraph.forEachEdge(nodeId, (edge, attributes, source, target) => {
          const otherNode = source === nodeId ? target : source
          const isOutgoing = source === nodeId

          // Get original edge dynamic ID for later reference
          const originalEdgeDynamicId = edge
          const edgeIndexInRawGraph = rawGraph.edgeDynamicIdMap[originalEdgeDynamicId]

          // Create new edge with updated node reference
          const newEdgeId = sigmaGraph.addEdge(
            isOutgoing ? newValue : otherNode,
            isOutgoing ? otherNode : newValue,
            attributes
          )

          // Track edges that need updating in the raw graph
          if (edgeIndexInRawGraph !== undefined) {
            edgesToUpdate.push({
              originalDynamicId: originalEdgeDynamicId,
              newEdgeId: newEdgeId,
              edgeIndex: edgeIndexInRawGraph
            })
          }

          // Remove the old edge
          sigmaGraph.dropEdge(edge)
        })

        // Remove the old node after all edges are processed
        sigmaGraph.dropNode(nodeId)

        // Update node reference in raw graph data
        const nodeIndex = rawGraph.nodeIdMap[nodeId]
        if (nodeIndex !== undefined) {
          rawGraph.nodes[nodeIndex].id = newValue
          rawGraph.nodes[nodeIndex].labels = [newValue]
          rawGraph.nodes[nodeIndex].properties.entity_id = newValue
          delete rawGraph.nodeIdMap[nodeId]
          rawGraph.nodeIdMap[newValue] = nodeIndex
        }

        // Update all edge references in raw graph data
        edgesToUpdate.forEach(({ originalDynamicId, newEdgeId, edgeIndex }) => {
          if (rawGraph.edges[edgeIndex]) {
            // Update source/target references
            if (rawGraph.edges[edgeIndex].source === nodeId) {
              rawGraph.edges[edgeIndex].source = newValue
            }
            if (rawGraph.edges[edgeIndex].target === nodeId) {
              rawGraph.edges[edgeIndex].target = newValue
            }

            // Update dynamic ID mappings
            rawGraph.edges[edgeIndex].dynamicId = newEdgeId
            delete rawGraph.edgeDynamicIdMap[originalDynamicId]
            rawGraph.edgeDynamicIdMap[newEdgeId] = edgeIndex
          }
        })

        // Update selected node in store
        set({ selectedNode: newValue, moveToSelectedNode: true })
      } else {
        // For non-NetworkX nodes or non-entity_id changes
        const nodeIndex = rawGraph.nodeIdMap[String(nodeId)]
        if (nodeIndex !== undefined) {
          const nodeRef = rawGraph.nodes[nodeIndex]
          nodeRef.properties[propertyName] = newValue
          if (propertyName === 'entity_id') {
            nodeRef.labels = [newValue]
            sigmaGraph.setNodeAttribute(String(nodeId), 'label', newValue)
          }
          if (propertyName === 'entity_type') {
            const { color, map, updated } = resolveNodeColor(newValue, state.typeColorMap)
            const resolvedColor = color || DEFAULT_NODE_COLOR
            nodeRef.color = resolvedColor
            sigmaGraph.setNodeAttribute(String(nodeId), 'color', resolvedColor)
            if (updated) {
              set({ typeColorMap: map })
            }
          }
        }

        // Trigger a re-render by incrementing the version counter
        set((state) => ({ graphDataVersion: state.graphDataVersion + 1 }))
      }
    } catch (error) {
      console.error('Error updating node in graph:', error)
      throw createErrorWithCause('Failed to update node in graph', error)
    }
  },

  updateEdgeAndSelect: async (edgeId: string, dynamicId: string, sourceId: string, targetId: string, propertyName: string, newValue: string) => {
    // Get current state
    const state = get()
    const { sigmaGraph, rawGraph } = state

    // Validate graph state
    if (!sigmaGraph || !rawGraph) {
      return
    }

    try {
      const edgeIndex = rawGraph.edgeIdMap[String(edgeId)]
      if (edgeIndex !== undefined && rawGraph.edges[edgeIndex]) {
        rawGraph.edges[edgeIndex].properties[propertyName] = newValue
        if(dynamicId !== undefined && propertyName === 'keywords') {
          sigmaGraph.setEdgeAttribute(dynamicId, 'label', newValue)
        }
      }

      // Trigger a re-render by incrementing the version counter
      set((state) => ({ graphDataVersion: state.graphDataVersion + 1 }))

      // Update selected edge in store to ensure UI reflects changes
      set({ selectedEdge: dynamicId })
    } catch (error) {
      console.error(`Error updating edge ${sourceId}->${targetId} in graph:`, error)
      throw createErrorWithCause('Failed to update edge in graph', error)
    }
  }
}))

const useGraphStore = createSelectors(useGraphStoreBase)

export { useGraphStore }
