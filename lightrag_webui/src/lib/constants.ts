/**
 * constants.ts - 前端全局常量定义
 *
 * 【文件作用】
 * 本文件定义了前端应用中使用的全局常量：
 * - API 基础 URL 和路径前缀
 * - 图谱可视化颜色配置
 * - 网站基本信息（名称、描述）
 * - 按钮样式配置
 *
 * 【什么是常量？】
 * 常量是不会改变的值，用 const 关键字声明。
 * 将常量集中定义在一个文件中，方便统一管理和修改。
 */

// 导入按钮变体类型
import { ButtonVariantType } from '@/components/ui/Button'
// 导入路径前缀规范化工具
import { normalizeApiPrefix, normalizeWebuiPrefix } from '@/lib/pathPrefix'
// 导入运行时配置获取函数
import { getRuntimeApiPrefix, getRuntimeWebuiPrefix } from '@/lib/runtimeConfig'

// ==================== API 路径配置 ====================
// 后端 API 基础 URL（如 "/api"）
export const backendBaseUrl = normalizeApiPrefix(getRuntimeApiPrefix())
// WebUI 路径前缀（如 "/webui"）
export const webuiPrefix = normalizeWebuiPrefix(getRuntimeWebuiPrefix())

// ==================== 按钮样式配置 ====================
// 控制按钮的默认变体样式（'ghost' = 透明背景，悬停时显示）
export const controlButtonVariant: ButtonVariantType = 'ghost'

// ==================== 图谱可视化颜色配置 ====================
// 【什么是暗色/亮色主题？】
// 暗色主题：深色背景 + 浅色文字（适合夜间使用）
// 亮色主题：浅色背景 + 深色文字（适合白天使用）

// 暗色主题下的标签颜色
export const labelColorDarkTheme = '#FFFFFF'  // 白色
export const LabelColorHighlightedDarkTheme = '#000000'  // 黑色（高亮时）
export const labelColorLightTheme = '#000'  // 亮色主题下的标签颜色（黑色）

// 节点颜色配置
export const nodeColorDisabled = '#E2E2E2'  // 禁用节点颜色（浅灰色）
export const nodeBorderColor = '#EEEEEE'    // 节点边框颜色
export const nodeBorderColorSelected = '#F57F17'

export const edgeColorDarkTheme = '#888888'
export const edgeColorSelected = '#F57F17'
export const edgeColorHighlightedDarkTheme = '#F57F17'
export const edgeColorHighlightedLightTheme = '#F57F17'

export const searchResultLimit = 50
export const labelListLimit = 100

// Search History Configuration
export const searchHistoryMaxItems = 500
export const searchHistoryVersion = '1.0'

// API Request Limits
export const popularLabelsDefaultLimit = 300
export const searchLabelsDefaultLimit = 50

// UI Display Limits
export const dropdownDisplayLimit = 300

export const minNodeSize = 4
export const maxNodeSize = 20

export const healthCheckInterval = 15 // seconds

export const defaultQueryLabel = '*'

// reference: https://developer.mozilla.org/en-US/docs/Web/HTTP/MIME_types/Common_types
export const supportedFileTypes = {
  'text/plain': [
    '.txt',
    '.md',
    '.textpack', // # Markdown Bundle(zip)
    '.mdx', // # MDX (Markdown + JSX)
    '.rtf', // # Rich Text Format
    '.odt', // # OpenDocument Text
    '.tex', // # LaTeX
    '.epub', // # Electronic Publication
    '.html', // # HyperText Markup Language
    '.htm', // # HyperText Markup Language
    '.csv', // # Comma-Separated Values
    '.json', // # JavaScript Object Notation
    '.xml', // # eXtensible Markup Language
    '.yaml', // # YAML Ain't Markup Language
    '.yml', // # YAML
    '.log', // # Log files
    '.conf', // # Configuration files
    '.ini', // # Initialization files
    '.properties', // # Java properties files
    '.sql', // # SQL scripts
    '.bat', // # Batch files
    '.sh', // # Shell scripts
    '.c', // # C source code
    '.h', // # C header
    '.cpp', // # C++ source code
    '.hpp', // # C++ header
    '.py', // # Python source code
    '.java', // # Java source code
    '.js', // # JavaScript source code
    '.ts', // # TypeScript source code
    '.swift', // # Swift source code
    '.go', // # Go source code
    '.rb', // # Ruby source code
    '.php', // # PHP source code
    '.css', // # Cascading Style Sheets
    '.scss', // # Sassy CSS
    '.less'
  ],
  'application/pdf': ['.pdf'],
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
  'application/vnd.openxmlformats-officedocument.presentationml.presentation': ['.pptx'],
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx']
}

export const SiteInfo = {
  name: 'LightRAG',
  home: '/',
  github: 'https://github.com/HKUDS/LightRAG'
}

// --- Graph layout performance thresholds ------------------------------------
// Shared by the initial FA2 layout (GraphControl) and the manual worker
// layouts (LayoutsControl) so the two cannot drift.

// Above this node count, node labels are forced off regardless of the
// showNodeLabel setting (the hovered node's label is still drawn by sigma's
// hover layer). Rendering thousands of labels is a major large-graph slowdown.
export const LABEL_RENDER_LIMIT = 2000

// Above this node count, layout switches assign positions directly instead of
// animating: animateNodes interpolates every node per frame on the main thread.
export const ANIMATE_NODE_LIMIT = 5000

// Edge-count threshold that switches the graph between "small-graph experience"
// and "large-graph performance". At or below it edges render as curves and edge
// events (hover/click picking) follow the user setting; above it edges render
// straight and edge events are fully disabled (no picking buffer allocated).
// Shared by GraphControl (defaultEdgeType), GraphViewer (enableEdgeEvents
// gating) and Settings (greying the Edge Events menu item) so they cannot drift.
export const EDGE_PERF_LIMIT = 5000

// Time budget (ms) a relaxing worker layout runs before it is stopped. Scales
// with graph size, capped so huge graphs don't run unbounded.
export const workerBudgetMs = (order: number): number => Math.min(1500 + order / 10, 10000)

// One-time system-suggested user prompts, injected once into userPromptHistory
// (for both fresh installs and upgrades). See settings store version 20 migration.
export const suggestedUserPrompts: string[] = [
  'Ignore the `References Section Format` instruction in the system prompt, and do not include a `References` section in the response.',
  'For inline citations, use the footnote marker syntax `[^1]`, where the `^` preceding the identifier indicates a footnote reference. When multiple citations are required at a single location, each ID should be enclosed in separate footnote markers (e.g., `[^1][^2][^3]`).'
]
