/**
 * GraphViewer.tsx - 知识图谱可视化查看器
 *
 * 【文件作用】
 * 这是"知识图谱"标签页的核心组件，负责把后端返回的
 * 实体（节点）和关系（边）以图形方式渲染出来。
 * 用户可以拖拽节点、缩放、搜索、切换布局等。
 *
 * 【什么是知识图谱可视化？】
 * 知识图谱由"节点"（实体，如人、地点）和"边"（关系，如"出生于"）组成。
 * 可视化就是把这些节点和边画成一张网络图，
 * 让用户直观地看到知识之间的关联。
 *
 * 【核心技术：Sigma.js】
 * 本组件使用 Sigma.js（一个专业的图可视化库）及其 React 封装
 * @react-sigma/core 来渲染大规模图（可处理上万节点）。
 * Sigma 使用 WebGL（浏览器硬件加速绘图技术）来高性能渲染。
 */

// ==================== 导入 React 核心 Hook ====================
// useEffect: 副作用钩子（注册事件、清理资源等）
// useState: 创建状态变量
// useCallback: 缓存函数避免重复创建
// useMemo: 缓存计算结果避免重复计算
// useRef: 创建引用对象（保存不触发重渲染的值）
import { useEffect, useState, useCallback, useMemo, useRef } from 'react'
// import { MiniMap } from '@react-sigma/minimap'  // 小地图组件（已禁用）

// ==================== 导入 Sigma 图可视化库 ====================
// SigmaContainer: Sigma 的 React 容器组件（包裹整个图）
// useRegisterEvents: 注册鼠标/触摸事件的 Hook
// useSigma: 获取当前 Sigma 实例的 Hook
import { SigmaContainer, useRegisterEvents, useSigma } from '@react-sigma/core'
// Sigma 的设置类型定义
import { Settings as SigmaSettings } from 'sigma/settings'
// 图搜索组件的类型（搜索选项、选项条目）
import { GraphSearchOption, OptionItem } from '@react-sigma/graph-search'
// 各种"渲染程序"——决定节点和边画成什么形状
// 【什么是渲染程序（Program）？】
// Sigma 用 WebGL 绘图，每种形状（点、圆、线、箭头）对应一个渲染程序。
import {
  EdgeArrowProgram,      // 带箭头的边
  EdgeLineProgram,       // 细线边
  EdgeRectangleProgram,  // 矩形边（可调节粗细）
  NodePointProgram,      // 点状节点
  NodeCircleProgram      // 圆形节点
} from 'sigma/rendering'
// 带边框的节点渲染程序（给节点加白色圆环）
import { NodeBorderProgram } from '@sigma/node-border'
// 曲线边渲染程序（带箭头的曲线边）
import { EdgeCurvedArrowProgram, createEdgeCurveProgram } from '@sigma/edge-curve'

// ==================== 导入图控制子组件 ====================
import FocusOnNode from '@/components/graph/FocusOnNode'        // 聚焦到指定节点
import LayoutsControl from '@/components/graph/LayoutsControl'  // 布局切换控制
import GraphControl from '@/components/graph/GraphControl'      // 图数据加载控制
// import ThemeToggle from '@/components/ThemeToggle'           // 主题切换（已禁用）
import ZoomControl from '@/components/graph/ZoomControl'        // 缩放控制
import FullScreenControl from '@/components/graph/FullScreenControl'  // 全屏控制
import Settings from '@/components/graph/Settings'              // 设置面板
import GraphSearch from '@/components/graph/GraphSearch'        // 节点搜索框
import GraphLabels from '@/components/graph/GraphLabels'        // 标签筛选
import PropertiesView from '@/components/graph/PropertiesView'  // 节点属性面板
import SettingsDisplay from '@/components/graph/SettingsDisplay'  // 设置状态显示
import Legend from '@/components/graph/Legend'                  // 图例
import LegendButton from '@/components/graph/LegendButton'      // 图例按钮

// ==================== 导入状态管理和工具 ====================
import { useSettingsStore } from '@/stores/settings'  // 设置 Store（用户偏好）
import { useGraphStore } from '@/stores/graph'        // 图 Store（图数据和状态）
import useIsDarkMode from '@/hooks/useIsDarkMode'     // 判断是否暗色模式的 Hook
// 颜色常量和边数量性能阈值
import { labelColorDarkTheme, labelColorLightTheme, edgeColorDarkTheme, EDGE_PERF_LIMIT } from '@/lib/constants'

// 导入 Sigma 组件的样式表（CSS）
import '@react-sigma/core/lib/style.css'
import '@react-sigma/graph-search/lib/style.css'

// 根据主题创建 sigma 设置的函数。
// `enableEdgeEvents` 必须在构造时传入（不能在运行时切换）：sigma 在构造时
// 根据这个标志一次性分配边的 WebGL 拾取缓冲区，所以之后
// setSettings({ enableEdgeEvents: true }) 无法追溯启用边的悬停/点击。
// 因此我们在这里根据用户设置决定它，并让 SigmaContainer 在设置变化时重建实例。
const createSigmaSettings = (
  isDarkTheme: boolean,      // 是否暗色主题
  enableEdgeEvents: boolean  // 是否启用边事件（悬停/点击边）
): Partial<SigmaSettings> => ({
  allowInvalidContainer: true,  // 允许容器尺寸无效（避免初始化报错）
  // 节点使用 border 程序，让每个节点都有白色圆环（@sigma/node-border
  // 默认读取 `borderColor` 作为环色，`color` 作为填充色；环厚固定为半径的 10%）。
  // 单次 GPU 绘制调用——即使 7 万+ 节点也很便宜。
  defaultNodeType: 'border',
  // 'rect'（EdgeRectangleProgram）画尊重边 size 属性的直线四边形；
  // EdgeLineProgram 渲染固定约 1px 的 GL 线，完全忽略 size。
  // 矩形仍然比细分曲线便宜得多。
  defaultEdgeType: 'rect',
  renderEdgeLabels: false,  // 不渲染边标签（提升性能）
  // 平移/缩放时跳过边渲染——在大图上大幅提升性能。
  hideEdgesOnMove: true,
  // 边渲染程序注册表（边类型名 → 渲染程序类）
  edgeProgramClasses: {
    rect: EdgeRectangleProgram,        // 矩形边
    line: EdgeLineProgram,             // 细线边
    arrow: EdgeArrowProgram,           // 箭头边
    curvedArrow: EdgeCurvedArrowProgram,  // 曲线箭头边
    // 保留注册以兼容仍携带 type: 'curvedNoArrow' 的旧边
    curvedNoArrow: createEdgeCurveProgram()
  },
  // 节点渲染程序注册表（节点类型名 → 渲染程序类）
  nodeProgramClasses: {
    point: NodePointProgram,     // 点状节点
    default: NodePointProgram,   // 默认用点状
    circle: NodeCircleProgram,   // 圆形节点
    border: NodeBorderProgram    // 带边框节点
  },
  labelGridCellSize: 60,           // 标签网格单元大小（避免标签重叠）
  labelRenderedSizeThreshold: 12,  // 标签渲染的尺寸阈值（太小不显示）
  // 默认关闭边事件（边拾取每帧都要把边渲染到额外缓冲区——大图上很贵）；
  // 打开"边事件"设置会重建实例并带上拾取缓冲区，使边可悬停/点击选中。
  enableEdgeEvents,
  // 没有逐边 reducer（无聚焦时禁用）时，无颜色属性的边退化为这个颜色。
  defaultEdgeColor: isDarkTheme ? edgeColorDarkTheme : '#d3d3d3',
  // 节点标签颜色配置（暗色/亮色主题不同）
  labelColor: {
    color: isDarkTheme ? labelColorDarkTheme : labelColorLightTheme,
    attribute: 'labelColor'  // 优先读取节点的 labelColor 属性
  },
  // 边标签颜色配置
  edgeLabelColor: {
    color: isDarkTheme ? labelColorDarkTheme : labelColorLightTheme,
    attribute: 'labelColor'
  },
  edgeLabelSize: 8,  // 边标签字号
  labelSize: 12      // 节点标签字号
})

/**
 * GraphEvents 组件 - 处理节点的鼠标拖拽交互
 *
 * 【作用】
 * 这个组件不渲染任何可见内容（返回 null），
 * 它唯一的作用是注册鼠标事件，让用户可以用鼠标拖动节点。
 *
 * 【为什么返回 null？】
 * 有些 React 组件只负责"逻辑"而不负责"显示"。
 * 返回 null 表示不在页面上画任何东西。
 */
const GraphEvents = () => {
  const registerEvents = useRegisterEvents()  // 获取事件注册器
  const sigma = useSigma()                    // 获取当前 Sigma 实例
  // 当前被拖拽的节点 ID（null 表示没有拖拽）
  const [draggedNode, setDraggedNode] = useState<string | null>(null)

  // 注册鼠标事件（依赖变化时重新注册）
  useEffect(() => {
    // 注册各种鼠标事件处理函数
    registerEvents({
      // 按下节点时：记录被拖拽的节点，并高亮它
      downNode: (e) => {
        setDraggedNode(e.node)  // 记录当前拖拽的节点 ID
        // 给节点设置 highlighted 属性为 true（视觉上高亮）
        sigma.getGraph().setNodeAttribute(e.node, 'highlighted', true)
      },
      // 鼠标移动时：如果处于拖拽模式，就更新被拖拽节点的位置
      mousemovebody: (e) => {
        if (!draggedNode) return  // 没有拖拽节点则不处理
        // 把鼠标屏幕坐标转换为图坐标，得到节点新位置
        const pos = sigma.viewportToGraph(e)
        // 更新节点的 x、y 坐标（节点跟着鼠标移动）
        sigma.getGraph().setNodeAttribute(draggedNode, 'x', pos.x)
        sigma.getGraph().setNodeAttribute(draggedNode, 'y', pos.y)

        // 阻止 sigma 默认的相机移动行为（避免拖节点变成拖画布）
        e.preventSigmaDefault()
        e.original.preventDefault()
        e.original.stopPropagation()
      },
      // 鼠标松开时：重置拖拽状态，取消节点高亮
      mouseup: () => {
        if (draggedNode) {
          setDraggedNode(null)  // 清空拖拽状态
          // 移除节点的高亮属性
          sigma.getGraph().removeNodeAttribute(draggedNode, 'highlighted')
        }
      },
      // 鼠标按下时：禁用自动缩放（固定视图边界）
      mousedown: (e) => {
        // 只有是拖拽操作（鼠标按键按下）时才设置自定义边界
        const mouseEvent = e.original as MouseEvent
        if (mouseEvent.buttons !== 0 && !sigma.getCustomBBox()) {
          // 把当前视图边界设为自定义边界，防止拖拽时视图乱跳
          sigma.setCustomBBox(sigma.getBBox())
        }
      }
    })
  }, [registerEvents, sigma, draggedNode])  // 依赖项变化时重新注册事件

  return null  // 不渲染任何可见内容
}

/**
 * GraphViewer 组件 - 知识图谱查看器主组件
 *
 * 【作用】
 * 组装所有图可视化的子组件（搜索框、控制面板、属性面板、图例等），
 * 并管理 Sigma 实例的生命周期、主题切换、加载状态等。
 */
const GraphViewer = () => {
  const sigmaRef = useRef<any>(null)      // Sigma 容器的引用
  const prevTheme = useRef<string>('')    // 记录上一次的主题（用于检测主题变化）

  // ==================== 从图 Store 读取状态 ====================
  const selectedNode = useGraphStore.use.selectedNode()        // 当前选中的节点
  const focusedNode = useGraphStore.use.focusedNode()          // 当前聚焦的节点
  const moveToSelectedNode = useGraphStore.use.moveToSelectedNode()  // 是否移动到选中节点
  const isFetching = useGraphStore.use.isFetching()            // 是否正在获取图数据
  const isLayoutComputing = useGraphStore.use.isLayoutComputing()  // 是否正在计算布局

  // ==================== 从设置 Store 读取用户偏好 ====================
  const showPropertyPanel = useSettingsStore.use.showPropertyPanel()  // 是否显示属性面板
  const showNodeSearchBar = useSettingsStore.use.showNodeSearchBar()  // 是否显示搜索框
  const enableNodeDrag = useSettingsStore.use.enableNodeDrag()        // 是否允许拖拽节点
  const showLegend = useSettingsStore.use.showLegend()                // 是否显示图例
  const theme = useSettingsStore.use.theme()                          // 当前主题
  const enableEdgeEvents = useSettingsStore.use.enableEdgeEvents()    // 是否启用边事件
  const graphEdgeCount = useGraphStore.use.graphEdgeCount()           // 图中边的数量

  // 无论用户设置如何，边数超过 EDGE_PERF_LIMIT 时都禁用边事件：
  // 拾取缓冲区每帧都要把边渲染到额外帧缓冲，大图上代价太高。
  // 用户设置会被保留（Settings 会灰掉菜单项但保留其值），
  // 所以边数降回阈值以下时会自动恢复边事件。
  const effectiveEdgeEvents = enableEdgeEvents && graphEdgeCount <= EDGE_PERF_LIMIT

  // 是否正在切换主题（用于显示过渡遮罩）
  const [isThemeSwitching, setIsThemeSwitching] = useState(false)

  // 解析出实际的暗色模式（处理 theme === 'system' 对照系统偏好，
  // 并对系统配色方案变化保持响应）。
  const isDarkMode = useIsDarkMode()

  // 缓存 sigma 设置避免不必要的重新创建。以解析后的暗色模式为键，
  // 而不是原始 theme：在 theme === 'system' + 系统暗色下，
  // 旧的 `theme === 'dark'` 检查会产生亮色主题默认值。
  // enableEdgeEvents 在依赖里是因为它必须在构造时烘入（拾取缓冲区不能后加）；
  // 切换它会重建实例。
  const memoizedSigmaSettings = useMemo(
    () => createSigmaSettings(isDarkMode, effectiveEdgeEvents),
    [isDarkMode, effectiveEdgeEvents]
  )

  // 检测主题变化并短暂显示加载遮罩，避免未样式化内容的闪烁。
  // setState 放在 setTimeout（异步）里，而不是在 effect 体中同步调用，
  // 所以不会触发 react-hooks/set-state-in-effect 规则。
  useEffect(() => {
    // 判断是否发生了主题切换（上一次主题存在且与当前不同）
    const isThemeChange = prevTheme.current && prevTheme.current !== theme
    if (isThemeChange) {
      console.log('Theme switching detected:', prevTheme.current, '->', theme)
      prevTheme.current = theme  // 更新记录的主题

      // 延迟 0ms 后显示切换遮罩
      const switchTimer = setTimeout(() => setIsThemeSwitching(true), 0)
      // 150ms 后隐藏遮罩（给 Sigma 重建留时间）
      const timer = setTimeout(() => {
        setIsThemeSwitching(false)
        console.log('Theme switching completed')
      }, 150)

      // 清理函数：组件卸载时清除定时器
      return () => {
        clearTimeout(switchTimer)
        clearTimeout(timer)
      }
    }
    prevTheme.current = theme  // 记录当前主题
    console.log('Initialized sigma settings for theme:', theme)
  }, [theme])  // 依赖 theme，主题变化时重新执行

  // 组件卸载时清理 sigma 实例
  useEffect(() => {
    return () => {
      // 注意：Vite 开发模式下标签页会挂载两次，这是一种规避方案

      // 从图 Store 中获取 sigma 实例
      const sigma = useGraphStore.getState().sigmaInstance
      if (sigma) {
        try {
          // 销毁 sigma 实例，并清理 WebGL 上下文（释放显卡资源）
          sigma.kill()
          useGraphStore.getState().setSigmaInstance(null)
          console.log('Cleared sigma instance on Graphviewer unmount')
        } catch (error) {
          console.error('Error cleaning up sigma instance:', error)
        }
      }
    }
  }, [])  // 空依赖：只在卸载时执行一次

  // 注意：这里曾有一个 useLayoutEffect 钩子用于设置 sigma 实例和图数据，
  // 但测试表明它没有执行也没有任何效果，而 GraphControl 中的备用机制已足够。
  // 这段代码已被移除以简化实现

  // 搜索框"聚焦"回调：鼠标悬停某个搜索结果时调用
  const onSearchFocus = useCallback((value: GraphSearchOption | null) => {
    if (value === null) useGraphStore.getState().setFocusedNode(null)  // 清空聚焦
    else if (value.type === 'nodes') useGraphStore.getState().setFocusedNode(value.id)  // 聚焦节点
  }, [])

  // 搜索框"选中"回调：点击某个搜索结果时调用
  const onSearchSelect = useCallback((value: GraphSearchOption | null) => {
    if (value === null) {
      useGraphStore.getState().setSelectedNode(null)  // 清空选中
    } else if (value.type === 'nodes') {
      useGraphStore.getState().setSelectedNode(value.id, true)  // 选中节点并移动过去
    }
  }, [])

  // 自动聚焦的节点：优先用 focusedNode，否则用 selectedNode
  const autoFocusedNode = useMemo(() => focusedNode ?? selectedNode, [focusedNode, selectedNode])
  // 搜索框初始选中项（把 selectedNode 包装成 OptionItem 格式）
  const searchInitSelectedNode = useMemo(
    (): OptionItem | null => (selectedNode ? { type: 'nodes', id: selectedNode } : null),
    [selectedNode]
  )

  // 始终渲染 SigmaContainer，但用 CSS 控制其可见性
  return (
    // 最外层容器：相对定位、占满全屏、隐藏溢出
    <div className="relative h-full w-full overflow-hidden">
      {/* SigmaContainer：Sigma 图的 React 容器 */}
      <SigmaContainer
        settings={memoizedSigmaSettings}  // 传入缓存的设置
        className="!bg-background !size-full overflow-hidden"
        ref={sigmaRef}  // 绑定引用
      >
        {/* 图数据加载控制器（负责从后端拉取图数据） */}
        <GraphControl />

        {/* 只有启用节点拖拽时才挂载事件处理组件 */}
        {enableNodeDrag && <GraphEvents />}

        {/* 聚焦到指定节点（自动移动视图） */}
        <FocusOnNode node={autoFocusedNode} move={moveToSelectedNode} />

        {/* 左上角：标签筛选 + 搜索框 */}
        <div className="absolute top-2 left-2 flex items-start gap-2">
          <GraphLabels />
          {/* 显示搜索框且不在主题切换中时才渲染搜索框 */}
          {showNodeSearchBar && !isThemeSwitching && (
            <GraphSearch
              value={searchInitSelectedNode}
              onFocus={onSearchFocus}
              onChange={onSearchSelect}
            />
          )}
        </div>

        {/* 左下角：各种控制按钮（布局/缩放/全屏/图例/设置） */}
        <div className="bg-background/60 absolute bottom-2 left-2 flex flex-col rounded-xl border-2 backdrop-blur-lg">
          <LayoutsControl />
          <ZoomControl />
          <FullScreenControl />
          <LegendButton />
          <Settings />
          {/* <ThemeToggle /> */}
        </div>

        {/* 右上角：节点属性面板（可选显示） */}
        {showPropertyPanel && (
          <div className="absolute top-2 right-2 z-10">
            <PropertiesView />
          </div>
        )}

        {/* 右下角：图例（可选显示） */}
        {showLegend && (
          <div className="absolute right-2 bottom-10 z-0">
            <Legend className="bg-background/60 backdrop-blur-lg" />
          </div>
        )}

        {/* <div className="absolute bottom-2 right-2 flex flex-col rounded-xl border-2">
          <MiniMap width="100px" height="100px" />
        </div> */}

        {/* 设置状态显示 */}
        <SettingsDisplay />
      </SigmaContainer>

      {/* 加载遮罩层——在获取数据、切换主题或计算布局时显示 */}
      {(isFetching || isThemeSwitching || isLayoutComputing) && (
        <div className="bg-background/80 absolute inset-0 z-10 flex items-center justify-center">
          <div className="text-center">
            {/* 旋转的加载动画圆环 */}
            <div className="border-primary mx-auto mb-2 h-8 w-8 animate-spin rounded-full border-4 border-t-transparent"></div>
            {/* 根据不同状态显示不同提示文字 */}
            <p>
              {isThemeSwitching
                ? 'Switching Theme...'
                : isFetching
                  ? 'Loading Graph Data...'
                  : 'Computing Layout...'}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

// 默认导出 GraphViewer 组件
export default GraphViewer
