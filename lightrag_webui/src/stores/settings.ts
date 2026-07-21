/**
 * 设置状态管理 —— 前端应用的全局设置存储
 *
 * 【文件作用】
 * 本文件使用 Zustand 状态管理库存储应用的所有用户设置：
 * - 主题设置（深色/浅色/跟随系统）
 * - 语言设置（多语言支持）
 * - 图谱查看器设置（节点标签、边标签、拖拽等）
 * - 检索设置（查询模式、Top-K、Token 限制等）
 * - 认证设置（API Key）
 *
 * 【什么是 Zustand？】
 * Zustand 是一个轻量级的 React 状态管理库。
 * 它比 Redux 更简单，不需要写很多模板代码。
 * 核心思想：创建一个"store"（仓库），存储全局状态，
 * 任何组件都可以读取和修改这个状态。
 *
 * 【持久化存储】
 * 使用 zustand/middleware 的 persist 中间件，
 * 设置会自动保存到浏览器的 localStorage，
 * 刷新页面后设置不会丢失。
 */

// ==================== 导入依赖 ====================
// create: Zustand 的核心函数，用于创建 store
import { create } from 'zustand'
// persist: 持久化中间件（自动保存到 localStorage）
// createJSONStorage: 创建 JSON 格式的存储适配器
import { persist, createJSONStorage } from 'zustand/middleware'
// createSelectors: 工具函数，自动创建状态选择器
import { createSelectors } from '@/lib/utils'
// 默认查询标签和建议的用户提示
import { defaultQueryLabel, suggestedUserPrompts } from '@/lib/constants'
// API 类型定义
import { Message, QueryRequest } from '@/api/lightrag'

// ==================== 类型定义 ====================
// 【TypeScript 类型别名】
// type 关键字定义一个类型别名，限制变量的可选值

// 主题类型：深色 | 浅色 | 跟随系统
type Theme = 'dark' | 'light' | 'system'
// 语言类型：支持 11 种语言
type Language = 'en' | 'zh' | 'fr' | 'ar' | 'zh_TW' | 'ru' | 'ja' | 'de' | 'uk' | 'ko' | 'vi'
// 标签页类型：文档 | 知识图谱 | 检索 | API
type Tab = 'documents' | 'knowledge-graph' | 'retrieval' | 'api'

// ==================== 状态接口定义 ====================
// 【interface 是什么？】
// interface 定义了一个对象的"形状"（有哪些属性和方法）。
// 就像一份合同，规定 store 必须包含哪些状态和操作方法。

interface SettingsState {
  // --- 文档管理器设置 ---
  showFileName: boolean                    // 是否显示文件名
  setShowFileName: (show: boolean) => void // 设置是否显示文件名

  documentsPageSize: number                    // 文档列表每页数量
  setDocumentsPageSize: (size: number) => void // 设置每页数量

  // --- 用户提示历史 ---
  userPromptHistory: string[]                        // 用户提示历史记录
  addUserPromptToHistory: (prompt: string) => void   // 添加提示到历史
  setUserPromptHistory: (history: string[]) => void  // 设置历史记录

  // --- 图谱查看器设置 ---
  showPropertyPanel: boolean    // 是否显示属性面板
  showNodeSearchBar: boolean    // 是否显示节点搜索栏
  showLegend: boolean           // 是否显示图例
  setShowLegend: (show: boolean) => void

  showNodeLabel: boolean        // 是否显示节点标签
  enableNodeDrag: boolean       // 是否允许拖拽节点

  showEdgeLabel: boolean              // 是否显示边标签
  enableHideUnselectedEdges: boolean  // 是否隐藏未选中的边
  enableEdgeEvents: boolean           // 是否启用边事件

  minEdgeSize: number                  // 最小边粗细
  setMinEdgeSize: (size: number) => void

  maxEdgeSize: number                  // 最大边粗细
  setMaxEdgeSize: (size: number) => void

  graphQueryMaxDepth: number                    // 图谱查询最大深度
  setGraphQueryMaxDepth: (depth: number) => void

  graphMaxNodes: number                                      // 图谱最大节点数
  setGraphMaxNodes: (nodes: number, triggerRefresh?: boolean) => void

  backendMaxGraphNodes: number | null                       // 后端最大图节点数
  setBackendMaxGraphNodes: (maxNodes: number | null) => void

  // --- 检索设置 ---
  queryLabel: string                        // 当前查询标签
  setQueryLabel: (queryLabel: string) => void

  retrievalHistory: Message[]                       // 检索历史记录
  setRetrievalHistory: (history: Message[]) => void

  querySettings: Omit<QueryRequest, 'query'>               // 查询设置（不含 query 字段）
  updateQuerySettings: (settings: Partial<QueryRequest>) => void  // 更新查询设置

  // --- 认证设置 ---
  apiKey: string | null                // API 密钥
  setApiKey: (key: string | null) => void

  // --- 应用设置 ---
  theme: Theme                    // 主题
  setTheme: (theme: Theme) => void

  language: Language                    // 语言
  setLanguage: (lang: Language) => void

  enableHealthCheck: boolean                    // 是否启用健康检查
  setEnableHealthCheck: (enable: boolean) => void

  currentTab: Tab                    // 当前标签页
  setCurrentTab: (tab: Tab) => void

  // 搜索标签下拉刷新触发器（非持久化，仅运行时）
  searchLabelDropdownRefreshTrigger: number
  triggerSearchLabelDropdownRefresh: () => void
}

// ==================== 创建 Zustand Store ====================
// 【create<SettingsState>()】
// create 是 Zustand 的核心函数，创建一个全局状态仓库。
// <SettingsState> 是 TypeScript 泛型，告诉 Zustand 这个 store 的形状。
//
// 【persist 中间件】
// persist 会自动将状态保存到 localStorage，
// 刷新页面后状态不会丢失。
// name: 'settings-storage' 是 localStorage 中的键名。

const useSettingsStoreBase = create<SettingsState>()(
  persist(
    // set 是 Zustand 提供的函数，用于更新状态
    // 调用 set({ key: value }) 会合并更新状态
    (set) => ({
      // --- 默认状态值 ---
      theme: 'system',           // 默认跟随系统主题
      language: 'en',            // 默认英语
      showPropertyPanel: true,   // 默认显示属性面板
      showNodeSearchBar: true,   // 默认显示搜索栏
      showLegend: false,         // 默认不显示图例

      showNodeLabel: true,       // 默认显示节点标签
      enableNodeDrag: true,      // 默认允许拖拽

      showEdgeLabel: false,            // 默认不显示边标签
      enableHideUnselectedEdges: true, // 默认隐藏未选中边
      enableEdgeEvents: false,         // 默认禁用边事件

      minEdgeSize: 1,            // 最小边粗细
      maxEdgeSize: 1,            // 最大边粗细

      graphQueryMaxDepth: 3,     // 图谱查询最大深度（3 层）
      graphMaxNodes: 1000,       // 图谱最大节点数
      backendMaxGraphNodes: null, // 后端最大节点数（null = 未获取）

      queryLabel: defaultQueryLabel,  // 默认查询标签

      enableHealthCheck: true,   // 默认启用健康检查

      apiKey: null,              // 默认无 API Key

      currentTab: 'documents',   // 默认显示文档标签页
      showFileName: false,       // 默认不显示文件名
      documentsPageSize: 10,     // 默认每页 10 条

      retrievalHistory: [],      // 检索历史（初始为空）
      userPromptHistory: [...suggestedUserPrompts],  // 用户提示历史（初始为建议提示）

      // --- 查询设置默认值 ---
      // 这些是发送给后端 API 的查询参数
      querySettings: {
        mode: 'mix',              // 查询模式：mix = 混合检索（推荐）
        top_k: 40,                // 从知识图谱检索的实体/关系数量
        chunk_top_k: 20,          // 检索的文本块数量
        max_entity_tokens: 6000,  // 实体上下文最大 Token 数
        max_relation_tokens: 8000, // 关系上下文最大 Token 数
        max_total_tokens: 30000,  // 总上下文最大 Token 数
        only_need_context: false, // 是否只返回上下文（不生成回答）
        only_need_prompt: false,  // 是否只返回 prompt（不发送请求）
        stream: true,             // 是否流式输出（逐字显示）
        history_turns: 0,         // 历史对话轮数（0 = 不携带历史）
        user_prompt: '',          // 用户自定义提示词
        enable_rerank: true       // 是否启用重排序（提高检索精度）
      },

      setTheme: (theme: Theme) => set({ theme }),

      setLanguage: (language: Language) => {
        set({ language })
      },

      setQueryLabel: (queryLabel: string) =>
        set({
          queryLabel
        }),

      setGraphQueryMaxDepth: (depth: number) => set({ graphQueryMaxDepth: depth }),

      setGraphMaxNodes: (nodes: number, triggerRefresh: boolean = false) => {
        const state = useSettingsStore.getState();
        if (state.graphMaxNodes === nodes) {
          return;
        }

        if (triggerRefresh) {
          const currentLabel = state.queryLabel;
          // Atomically update both the node count and the query label to trigger a refresh.
          set({ graphMaxNodes: nodes, queryLabel: '' });

          // Restore the label after a short delay.
          setTimeout(() => {
            set({ queryLabel: currentLabel });
          }, 300);
        } else {
          set({ graphMaxNodes: nodes });
        }
      },

      setBackendMaxGraphNodes: (maxNodes: number | null) => set({ backendMaxGraphNodes: maxNodes }),

      setMinEdgeSize: (size: number) => set({ minEdgeSize: size }),

      setMaxEdgeSize: (size: number) => set({ maxEdgeSize: size }),

      setEnableHealthCheck: (enable: boolean) => set({ enableHealthCheck: enable }),

      setApiKey: (apiKey: string | null) => set({ apiKey }),

      setCurrentTab: (tab: Tab) => set({ currentTab: tab }),

      setRetrievalHistory: (history: Message[]) => set({ retrievalHistory: history }),

      updateQuerySettings: (settings: Partial<QueryRequest>) => {
        // Filter out history_turns to prevent changes, always keep it as 0
        const filteredSettings = { ...settings }
        delete filteredSettings.history_turns
        set((state) => ({
          querySettings: { ...state.querySettings, ...filteredSettings, history_turns: 0 }
        }))
      },

      setShowFileName: (show: boolean) => set({ showFileName: show }),
      setShowLegend: (show: boolean) => set({ showLegend: show }),
      setDocumentsPageSize: (size: number) => set({ documentsPageSize: size }),

      // User prompt history methods
      addUserPromptToHistory: (prompt: string) => {
        if (!prompt.trim()) return

        set((state) => {
          const newHistory = [...state.userPromptHistory]

          // Remove existing occurrence if found
          const existingIndex = newHistory.indexOf(prompt)
          if (existingIndex !== -1) {
            newHistory.splice(existingIndex, 1)
          }

          // Add to beginning
          newHistory.unshift(prompt)

          // Keep only last 12 items
          if (newHistory.length > 12) {
            newHistory.splice(12)
          }

          return { userPromptHistory: newHistory }
        })
      },

      setUserPromptHistory: (history: string[]) => set({ userPromptHistory: history }),

      // Search label dropdown refresh trigger (not persisted)
      searchLabelDropdownRefreshTrigger: 0,
      triggerSearchLabelDropdownRefresh: () =>
        set((state) => ({
          searchLabelDropdownRefreshTrigger: state.searchLabelDropdownRefreshTrigger + 1
        }))
    }),
    {
      name: 'settings-storage',
      storage: createJSONStorage(() => localStorage),
      version: 20,
      migrate: (state: any, version: number) => {
        if (version < 2) {
          state.showEdgeLabel = false
        }
        if (version < 3) {
          state.queryLabel = defaultQueryLabel
        }
        if (version < 4) {
          state.showPropertyPanel = true
          state.showNodeSearchBar = true
          state.showNodeLabel = true
          state.enableHealthCheck = true
          state.apiKey = null
        }
        if (version < 5) {
          state.currentTab = 'documents'
        }
        if (version < 6) {
          state.querySettings = {
            mode: 'global',
            response_type: 'Multiple Paragraphs',
            top_k: 10,
            max_token_for_text_unit: 4000,
            max_token_for_global_context: 4000,
            max_token_for_local_context: 4000,
            only_need_context: false,
            only_need_prompt: false,
            stream: true,
            history_turns: 0,
            hl_keywords: [],
            ll_keywords: []
          }
          state.retrievalHistory = []
        }
        if (version < 7) {
          state.graphQueryMaxDepth = 3
        }
        if (version < 8) {
          state.graphMinDegree = 0
          state.language = 'en'
        }
        if (version < 9) {
          state.showFileName = false
        }
        if (version < 10) {
          delete state.graphMinDegree // 删除废弃参数
          state.graphMaxNodes = 1000  // 添加新参数
        }
        if (version < 11) {
          state.minEdgeSize = 1
          state.maxEdgeSize = 1
        }
        if (version < 12) {
          // Clear retrieval history to avoid compatibility issues with MessageWithError type
          state.retrievalHistory = []
        }
        if (version < 13) {
          // Add user_prompt field for older versions
          if (state.querySettings) {
            state.querySettings.user_prompt = ''
          }
        }
        if (version < 14) {
          // Add backendMaxGraphNodes field for older versions
          state.backendMaxGraphNodes = null
        }
        if (version < 15) {
          // Add new querySettings
          state.querySettings = {
            ...state.querySettings,
            mode: 'mix',
            response_type: 'Multiple Paragraphs',
            top_k: 40,
            chunk_top_k: 10,
            max_entity_tokens: 10000,
            max_relation_tokens: 10000,
            max_total_tokens: 32000,
            enable_rerank: true,
            history_turns: 0,
          }
        }
        if (version < 16) {
          // Add documentsPageSize field for older versions
          state.documentsPageSize = 10
        }
        if (version < 17) {
          // Force history_turns to 0 for all users
          if (state.querySettings) {
            state.querySettings.history_turns = 0
          }
        }
        if (version < 18) {
          // Add userPromptHistory field for older versions
          state.userPromptHistory = []
        }
        if (version < 19) {
          // Remove deprecated response_type parameter
          if (state.querySettings) {
            delete state.querySettings.response_type
          }
        }
        if (version < 20) {
          // One-time injection of system-suggested prompts; append after any existing
          // history so user's own prompts keep priority. Skip any prompt already
          // present to avoid duplicate dropdown entries (matches the de-duping in
          // addUserPromptToHistory). version monotonicity makes this run at most once.
          const existing = state.userPromptHistory ?? []
          state.userPromptHistory = [
            ...existing,
            ...suggestedUserPrompts.filter((p: string) => !existing.includes(p))
          ]
        }
        return state
      }
    }
  )
)

const useSettingsStore = createSelectors(useSettingsStoreBase)

export { useSettingsStore, type Theme }
