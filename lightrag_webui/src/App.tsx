/**
 * App.tsx - LightRAG WebUI 的主应用组件
 *
 * 【文件作用】
 * 这是整个前端应用的"入口组件"（根组件），类似于建筑物的地基。
 * 所有其他页面组件（如图谱查看器、文档管理器、检索视图等）都嵌套在这个组件内部。
 *
 * 【什么是 React 组件？】
 * React 组件是构建用户界面的"积木块"。每个组件负责渲染页面的一部分。
 * 组件可以包含状态（会变化的数据）和生命周期（挂载、更新、卸载等阶段）。
 *
 * 【什么是 JSX？】
 * JSX 是一种在 JavaScript 中写 HTML 的语法糖。
 * 例如 <div>hello</div> 看起来像 HTML，但实际上是 JavaScript 代码。
 */

// ==================== 导入部分 ====================
// 【什么是 import？】
// import 语句用于从其他文件中引入（导入）我们需要使用的功能。
// 就像从工具箱中取出需要的工具一样。

// 从 React 库中导入 4 个核心 Hook（钩子函数）：
// - useState: 用于在组件中创建"状态变量"（会随时间变化的数据）
// - useCallback: 用于"缓存"一个函数，避免每次渲染都重新创建（性能优化）
// - useEffect: 用于执行"副作用"（如网络请求、定时器、订阅事件等）
// - useRef: 用于创建一个"引用对象"，可以在渲染之间保存值而不触发重新渲染
import { useState, useCallback, useEffect, useRef } from 'react'

// 导入主题提供器组件 - 用于管理应用的亮色/暗色主题切换
// 【什么是 Provider（提供器）？】
// Provider 是一种设计模式，它像"广播站"一样，让所有子组件都能访问某个共享数据（如主题设置）
import ThemeProvider from '@/components/ThemeProvider'

// 导入标签页可见性提供器 - 用于跟踪当前哪个标签页是可见的
import TabVisibilityProvider from '@/contexts/TabVisibilityProvider'

// 导入 API Key 警告弹窗组件 - 当 API 密钥无效或缺失时显示警告
import ApiKeyAlert from '@/components/ApiKeyAlert'

// 导入状态指示器组件 - 显示后端服务器的连接状态（如在线/离线）
import StatusIndicator from '@/components/status/StatusIndicator'

// 导入常量：SiteInfo 包含网站名称等基本信息，webuiPrefix 是 URL 路径前缀
import { SiteInfo, webuiPrefix } from '@/lib/constants'

// 导入状态管理 Store（仓库）：
// - useBackendState: 管理后端连接状态（是否在线、错误信息等）
// - useAuthStore: 管理用户认证状态（登录令牌、是否为访客模式等）
// 【什么是 Store？】
// Store 是全局状态管理工具（这里用的是 Zustand 库），
// 它像一个"全局变量仓库"，任何组件都可以读取和修改里面的数据。
import { useBackendState, useAuthStore } from '@/stores/state'

// 导入设置 Store - 管理用户的各种设置（如当前标签页、是否启用健康检查等）
import { useSettingsStore } from '@/stores/settings'

// 导入获取认证状态的 API 函数 - 向后端服务器发送请求，获取认证配置信息
import { getAuthStatus } from '@/api/lightrag'

// 导入网站头部组件 - 包含导航栏、标签切换等
import SiteHeader from '@/features/SiteHeader'

// 导入两种 API 错误类型常量 - 用于判断错误信息是否属于这两种情况
import { InvalidApiKeyError, RequireApiKeError } from '@/api/lightrag'

// 导入闪电图标组件 - 用作网站 Logo 的图标
import { ZapIcon } from 'lucide-react'

// ==================== 导入主要功能页面组件 ====================
// 知识图谱可视化查看器 - 以图形方式展示实体和关系
import GraphViewer from '@/features/GraphViewer'
// 文档管理器 - 上传、查看、删除文档
import DocumentManager from '@/features/DocumentManager'
// 检索视图 - 执行 RAG 查询并显示结果
import RetrievalView from '@/features/RetrievalView'
// API 站点 - 显示 API 文档和 Swagger UI
import ApiSite from '@/features/ApiSite'

// 导入标签页 UI 组件 - 用于实现多标签页切换效果
import { Tabs, TabsContent } from '@/components/ui/Tabs'

/**
 * App 函数组件 - 整个应用的主组件
 *
 * 【什么是函数组件？】
 * 在 React 中，一个返回 JSX（类 HTML 代码）的函数就是一个组件。
 * 函数名必须以大写字母开头（如 App），这是 React 的约定。
 *
 * 【返回值】
 * 返回 JSX 代码，描述了整个应用页面的结构和内容。
 */
function App() {
  // ==================== 状态和引用声明 ====================

  // 从后端状态 Store 中获取"消息"（如错误信息）
  // useBackendState.use.message() 是 Zustand 的 Hook 用法，当 message 变化时组件会重新渲染
  const message = useBackendState.use.message()

  // 从设置 Store 中获取"是否启用健康检查"的布尔值（true/false）
  const enableHealthCheck = useSettingsStore.use.enableHealthCheck()

  // 从设置 Store 中获取"当前激活的标签页"名称（如 "documents"、"knowledge-graph" 等）
  const currentTab = useSettingsStore.use.currentTab()

  // 创建"API Key 警告弹窗是否打开"的状态
  // useState(false) 表示初始值为 false（弹窗默认关闭）
  // 返回一个数组：[当前值, 修改值的函数]
  const [apiKeyAlertOpen, setApiKeyAlertOpen] = useState(false)

  // 创建"是否正在初始化"的状态，初始为 true（页面刚加载时显示加载中）
  const [initializing, setInitializing] = useState(true) // Add initializing state

  // 创建引用对象，防止在 Vite 开发模式下版本检查被重复执行
  // 【什么是 useRef？】
  // useRef 创建一个"容器"，它的 .current 属性可以保存任何值。
  // 与 useState 不同，修改 ref.current 不会触发组件重新渲染。
  // 常用于保存"标志位"或 DOM 元素引用。
  const versionCheckRef = useRef(false); // Prevent duplicate calls in Vite dev mode

  // 创建引用对象，防止健康检查在 Vite 开发模式下被重复初始化
  const healthCheckInitializedRef = useRef(false); // Prevent duplicate health checks in Vite dev mode

  /**
   * 处理 API Key 警告弹窗的打开/关闭状态变化
   *
   * 【什么是 useCallback？】
   * useCallback 会"记住"这个函数，只有在依赖项（第二个参数数组）变化时才重新创建。
   * 这样可以避免每次渲染都创建新函数，提升性能。
   *
   * @param open - 布尔值，true 表示弹窗打开，false 表示弹窗关闭
   */
  const handleApiKeyAlertOpenChange = useCallback((open: boolean) => {
    // 更新弹窗的打开/关闭状态
    setApiKeyAlertOpen(open)
    // 如果弹窗被关闭（open 为 false），则清除后端状态中的错误消息
    if (!open) {
      useBackendState.getState().clear()
    }
  }, []) // 空依赖数组 [] 表示这个函数永远不会被重新创建

  // 创建引用对象，用于跟踪组件是否仍然"挂载"在页面上
  // 【什么是组件挂载/卸载？】
  // 挂载 = 组件被添加到页面中（开始显示）
  // 卸载 = 组件从页面中移除（不再显示）
  const isMountedRef = useRef(true);

  // ==================== 生命周期：组件挂载/卸载跟踪 ====================
  /**
   * 【什么是 useEffect？】
   * useEffect 是 React 的"副作用钩子"，用于执行那些不属于渲染逻辑的操作，
   * 比如：设置定时器、发送网络请求、添加事件监听器等。
   *
   * 第二个参数 [] 是"依赖数组"：
   * - [] 空数组：只在组件第一次挂载时执行一次
   * - [a, b]：当 a 或 b 变化时重新执行
   * - 不传：每次渲染后都执行
   *
   * 如果 useEffect 返回一个函数，该函数会在组件卸载时执行（清理工作）。
   */
  useEffect(() => {
    // 组件挂载时，标记为"已挂载"
    isMountedRef.current = true;

    // 定义页面刷新/关闭时的处理函数
    const handleBeforeUnload = () => {
      // 页面即将卸载时，标记为"未挂载"
      isMountedRef.current = false;
    };

    // 在浏览器窗口上添加 "beforeunload" 事件监听器
    // 当用户刷新页面或关闭标签页时，会触发这个事件
    window.addEventListener('beforeunload', handleBeforeUnload);

    // 返回清理函数 - 组件卸载时执行
    return () => {
      isMountedRef.current = false;
      // 移除事件监听器，防止内存泄漏
      // 【什么是内存泄漏？】
      // 如果不移除监听器，即使组件已经不存在了，事件回调仍然会占用内存
      window.removeEventListener('beforeunload', handleBeforeUnload);
    };
  }, []); // 空依赖数组：只在组件首次挂载时执行一次

  // ==================== 健康检查逻辑 ====================
  /**
   * 健康检查 Effect - 定期检查后端服务器是否正常运行
   * 可以通过设置禁用此功能
   *
   * 依赖项 [enableHealthCheck, apiKeyAlertOpen]：
   * 当"是否启用健康检查"或"API Key 弹窗是否打开"变化时，重新执行此 Effect
   */
  useEffect(() => {
    // 定义健康检查的异步函数
    // 【什么是 async/await？】
    // async 标记一个函数为"异步函数"，表示里面可能有需要等待的操作（如网络请求）。
    // await 会"暂停"函数执行，等待异步操作完成后再继续。
    // 这样代码看起来像同步的，但实际不会阻塞页面。
    const performHealthCheck = async () => {
      try {
        // 只有组件仍然挂载在页面上时才执行健康检查
        // 这是为了防止组件已经卸载后还去更新它的状态（会导致错误）
        if (isMountedRef.current) {
          // 调用后端状态 Store 的 check() 方法，向后端发送健康检查请求
          await useBackendState.getState().check();
        }
      } catch (error) {
        // 如果健康检查出错（如网络断开），在控制台打印错误信息
        console.error('Health check error:', error);
      }
    };

    // 将健康检查函数注册到 Store 中，这样其他地方也可以触发健康检查
    useBackendState.getState().setHealthCheckFunction(performHealthCheck);

    // 如果健康检查被禁用，或者 API Key 弹窗正在显示，则停止健康检查定时器
    if (!enableHealthCheck || apiKeyAlertOpen) {
      useBackendState.getState().clearHealthCheckTimer();
      return; // 提前退出，不启动定时器
    }

    // 首次挂载时（或 enableHealthCheck 从 false 变为 true 时），
    // 标记健康检查已初始化
    if (!healthCheckInitializedRef.current) {
      healthCheckInitializedRef.current = true;
    }

    // 启动/重置健康检查定时器（每隔一段时间自动执行一次健康检查）
    useBackendState.getState().resetHealthCheckTimer();

    // 清理函数：组件卸载时清除定时器，防止内存泄漏
    return () => {
      useBackendState.getState().clearHealthCheckTimer();
    };
  }, [enableHealthCheck, apiKeyAlertOpen]); // 依赖项：这两个值变化时重新执行

  // ==================== 版本检查逻辑 ====================
  /**
   * 版本检查 Effect - 独立执行且只执行一次
   * 用于获取后端服务器的版本信息，并处理认证状态
   */
  useEffect(() => {
    // 定义版本检查的异步函数
    const checkVersion = async () => {
      // 防止在 Vite 开发模式下重复调用
      // 【为什么需要这个检查？】
      // Vite 的 HMR（热模块替换）在开发时可能导致 useEffect 执行两次，
      // 使用 ref 标志位可以确保逻辑只执行一次
      if (versionCheckRef.current) return;
      versionCheckRef.current = true;

      // 检查是否已经在登录页面获取过版本信息
      // sessionStorage 是浏览器提供的临时存储，关闭标签页后数据会消失
      const versionCheckedFromLogin = sessionStorage.getItem('VERSION_CHECKED_FROM_LOGIN') === 'true';
      if (versionCheckedFromLogin) {
        setInitializing(false); // 如果已经检查过，跳过初始化阶段
        return;
      }

      try {
        setInitializing(true); // 开始初始化（显示加载动画）

        // 从浏览器本地存储中获取之前保存的 API 令牌
        // localStorage 是浏览器的持久存储，关闭浏览器后数据仍然保留
        const token = localStorage.getItem('LIGHTRAG-API-TOKEN');

        // 向后端发送请求，获取认证状态和版本信息
        const status = await getAuthStatus();

        // 情况1：如果后端没有配置认证（auth_configured 为 false），且返回了新令牌
        if (!status.auth_configured && status.access_token) {
          // 使用新令牌进行"访客模式"登录
          useAuthStore.getState().login(
            status.access_token, // 使用后端返回的新令牌
            true, // true 表示访客模式（无需密码）
            status.core_version, // LightRAG 核心版本号
            status.api_version, // API 版本号
            status.webui_title || null, // WebUI 自定义标题（如果没有则为 null）
            status.webui_description || null // WebUI 自定义描述
          );
        } else if (token && (status.core_version || status.api_version || status.webui_title || status.webui_description)) {
          // 情况2：如果本地有旧令牌，且后端返回了版本信息
          // 判断是否为访客模式
          const isGuestMode = status.auth_mode === 'disabled' || useAuthStore.getState().isGuestMode;
          // 使用旧令牌登录
          useAuthStore.getState().login(
            token,
            isGuestMode,
            status.core_version,
            status.api_version,
            status.webui_title || null,
            status.webui_description || null
          );
        }

        // 在 sessionStorage 中设置标志，表示版本信息已经检查过
        // 这样刷新页面后不会重复检查
        sessionStorage.setItem('VERSION_CHECKED_FROM_LOGIN', 'true');
      } catch (error) {
        // 如果获取版本信息失败，在控制台记录错误
        console.error('Failed to get version info:', error);
      } finally {
        // 【什么是 finally？】
        // finally 块中的代码无论 try 成功还是 catch 到错误都会执行。
        // 确保即使出错，也能结束初始化状态（隐藏加载动画）
        setInitializing(false);
      }
    };

    // 执行版本检查
    checkVersion();
  }, []); // 空依赖数组确保只在组件挂载时执行一次

  /**
   * 处理标签页切换的回调函数
   * 当用户点击不同的标签（文档、图谱、检索、API）时调用
   *
   * @param tab - 被点击的标签页名称（字符串）
   */
  const handleTabChange = useCallback(
    // 将当前标签页设置到全局 Store 中
    // as any 是 TypeScript 的类型断言，告诉编译器"我知道这个类型是对的，不要报错"
    (tab: string) => useSettingsStore.getState().setCurrentTab(tab as any),
    [] // 空依赖数组：函数只创建一次
  )

  // ==================== 响应后端消息变化 ====================
  // 在渲染期间（而非通过 useEffect）响应后端消息变化
  // 这种方式避免了 react-hooks/set-state-in-effect 规则警告的级联渲染问题
  const [previousMessage, setPreviousMessage] = useState(message)
  // 如果当前消息与上一次记录的消息不同
  if (message !== previousMessage) {
    // 更新"上一次消息"的记录
    setPreviousMessage(message)
    // 如果消息包含"无效的 API Key"或"需要 API Key"错误
    if (message && (message.includes(InvalidApiKeyError) || message.includes(RequireApiKeError))) {
      // 打开 API Key 警告弹窗
      setApiKeyAlertOpen(true)
    }
  }

  // ==================== JSX 渲染部分 ====================
  /**
   * 【什么是 JSX 返回值？】
   * 组件函数返回的 JSX 描述了页面的 DOM 结构。
   * React 会根据这个结构在浏览器中创建/更新实际的 HTML 元素。
   *
   * 【条件渲染】
   * {condition ? <A /> : <B />} 是三元表达式条件渲染：
   * 如果 condition 为 true，渲染组件 A；否则渲染组件 B。
   */
  return (
    // ThemeProvider 包裹整个应用，提供主题（亮色/暗色）上下文
    <ThemeProvider>
      {/* TabVisibilityProvider 包裹内容，提供标签页可见性上下文 */}
      <TabVisibilityProvider>
        {initializing ? (
          // ===== 初始化中的加载状态 =====
          // 当 initializing 为 true 时显示这个加载界面
          <div className="flex h-screen w-screen flex-col">
            {/* 简化版头部导航栏 - 与正式头部结构保持一致以避免布局跳动 */}
            {/* className 中的内容是 Tailwind CSS 工具类：
                - flex: 使用弹性布局
                - h-10: 高度为 2.5rem
                - sticky top-0: 固定在页面顶部
                - z-50: 层级为 50（在最上层）
                - backdrop-blur: 背景模糊效果 */}
            <header className="border-border/40 bg-background/95 supports-[backdrop-filter]:bg-background/60 sticky top-0 z-50 flex h-10 w-full border-b px-4 backdrop-blur">
              {/* 左侧 Logo 区域 */}
              <div className="min-w-[200px] w-auto flex items-center">
                <a href={webuiPrefix} className="flex items-center gap-2">
                  {/* 闪电图标，绿色，4x4 大小 */}
                  <ZapIcon className="size-4 text-emerald-400" aria-hidden="true" />
                  {/* 网站名称（粗体） */}
                  <span className="font-bold md:inline-block">{SiteInfo.name}</span>
                </a>
              </div>

              {/* 中间空白区域 - 用于保持与正式头部相同的布局 */}
              <div className="flex h-10 flex-1 items-center justify-center">
              </div>

              {/* 右侧空白区域 - 用于保持与正式头部相同的布局 */}
              <nav className="w-[200px] flex items-center justify-end">
              </nav>
            </header>

            {/* 加载指示器 - 显示旋转动画和"Initializing..."文字 */}
            <div className="flex flex-1 items-center justify-center">
              <div className="text-center">
                {/* 旋转的圆环动画：
                    - animate-spin: 旋转动画
                    - border-4 border-primary border-t-transparent: 上边框透明形成"缺口"效果 */}
                <div className="mb-2 h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent mx-auto"></div>
                <p>Initializing...</p>
              </div>
            </div>
          </div>
        ) : (
          // ===== 初始化完成后的主界面 =====
          <main className="flex h-screen w-screen overflow-hidden">
            {/* Tabs 组件 - 管理多个标签页的切换
                - defaultValue: 默认激活的标签页
                - onValueChange: 标签页切换时的回调函数 */}
            <Tabs
              defaultValue={currentTab}
              className="!m-0 flex grow flex-col !p-0 overflow-hidden"
              onValueChange={handleTabChange}
            >
              {/* 网站头部 - 包含导航标签和工具按钮 */}
              <SiteHeader />
              {/* 标签页内容区域 */}
              <div className="relative grow">
                {/* 文档管理标签页 - 上传和管理文档 */}
                <TabsContent value="documents" className="absolute top-0 right-0 bottom-0 left-0 overflow-auto">
                  <DocumentManager />
                </TabsContent>
                {/* 知识图谱标签页 - 可视化展示实体和关系网络 */}
                <TabsContent value="knowledge-graph" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                  <GraphViewer />
                </TabsContent>
                {/* 检索标签页 - 执行 RAG 查询 */}
                <TabsContent value="retrieval" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                  <RetrievalView />
                </TabsContent>
                {/* API 文档标签页 - 展示 Swagger API 文档 */}
                <TabsContent value="api" className="absolute top-0 right-0 bottom-0 left-0 overflow-hidden">
                  <ApiSite />
                </TabsContent>
              </div>
            </Tabs>
            {/* 状态指示器 - 只在启用健康检查时显示（显示后端连接状态） */}
            {enableHealthCheck && <StatusIndicator />}
            {/* API Key 警告弹窗 */}
            <ApiKeyAlert open={apiKeyAlertOpen} onOpenChange={handleApiKeyAlertOpenChange} />
          </main>
        )}
      </TabVisibilityProvider>
    </ThemeProvider>
  )
}

// 将 App 组件作为默认导出
// 【什么是 export default？】
// export default 表示这个文件主要导出一个东西。
// 其他文件可以用 import App from './App' 来引入它。
export default App
