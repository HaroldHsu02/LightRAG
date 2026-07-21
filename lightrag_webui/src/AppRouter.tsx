/**
 * AppRouter.tsx - 应用路由入口（前端页面的"交通指挥中心"）
 *
 * 【文件作用】
 * 这个文件是整个前端应用的"路由"（Router）。
 * 路由决定了用户访问不同网址时看到哪个页面：
 * - 访问 /login → 显示登录页面
 * - 访问其他路径 → 显示主应用（但需要先登录）
 *
 * 【什么是路由（Router）？】
 * 就像火车站的调度员决定每列火车去哪个站台，
 * 路由决定每个网址显示哪个页面组件。
 * 这里用的是 HashRouter（网址中带 # 号，如 example.com/#/login）。
 *
 * 【认证保护】
 * 用户必须先登录（有有效的 token）才能访问主应用，
 * 否则会被自动重定向到登录页。
 */
import '@/lib/extensions'; // 导入所有全局扩展（为内置类型添加额外方法）
// 从 react-router-dom 导入路由相关组件：
// HashRouter: 基于 URL 哈希的路由器
// Routes/Route: 定义路由规则
// useNavigate: 用于程序化跳转页面的钩子
import { HashRouter as Router, Routes, Route, useNavigate } from 'react-router-dom'
import { useEffect, useState } from 'react' // React 钩子：副作用、状态
import { useAuthStore } from '@/stores/state' // 认证状态仓库（是否已登录）
import { navigationService } from '@/services/navigation' // 导航服务（全局跳转）
import { Toaster } from 'sonner' // 消息提示组件（弹出通知）
import App from './App' // 主应用组件
import LoginPage from '@/features/LoginPage' // 登录页面组件
import ThemeProvider from '@/components/ThemeProvider' // 主题提供者（深色/浅色模式）

// ==================== 应用内容组件 ====================
// 负责认证检查和路由分发
const AppContent = () => {
  // initializing: 是否正在初始化（检查登录状态中）
  const [initializing, setInitializing] = useState(true)
  // 从认证仓库获取"是否已登录"状态
  const { isAuthenticated } = useAuthStore()
  // 获取页面跳转函数
  const navigate = useNavigate()

  // 将 navigate 函数注册到全局导航服务
  // （这样其他地方也能通过 navigationService 跳转页面）
  useEffect(() => {
    navigationService.setNavigate(navigate)
  }, [navigate])

  // 【Token 有效性检查】
  // 组件加载时检查本地是否有有效的登录凭证
  useEffect(() => {

    // 定义异步检查函数
    const checkAuth = async () => {
      try {
        // 从浏览器本地存储读取 API Token
        const token = localStorage.getItem('LIGHTRAG-API-TOKEN')

        // 如果有 token 且已认证，初始化完成
        if (token && isAuthenticated) {
          setInitializing(false);
          return;
        }

        // 如果没有 token，登出（清除认证状态）
        if (!token) {
          useAuthStore.getState().logout()
        }
      } catch (error) {
        // 检查出错，记录错误
        console.error('Auth initialization error:', error)
        if (!isAuthenticated) {
          useAuthStore.getState().logout()
        }
      } finally {
        // 无论成功还是失败，都结束初始化状态
        setInitializing(false)
      }
    }

    checkAuth() // 执行检查

    // 清理函数（组件卸载时执行，这里无需清理）
    return () => {
    }
  }, [isAuthenticated]) // 当认证状态变化时重新检查

  // 【路由保护重定向】
  // 如果未登录却访问了需要登录的页面，自动跳转到登录页
  useEffect(() => {
    if (!initializing && !isAuthenticated) {
      // 获取当前路径（去掉 # 号）
      const currentPath = window.location.hash.slice(1);
      // 如果当前不在登录页，重定向到登录页
      if (currentPath !== '/login') {
        console.log('Not authenticated, redirecting to login');
        navigate('/login');
      }
    }
  }, [initializing, isAuthenticated, navigate]);

  // 初始化期间什么都不显示（避免闪烁）
  if (initializing) {
    return null
  }

  // 【路由规则定义】
  return (
    <Routes>
      {/* /login 路径 → 显示登录页面 */}
      <Route path="/login" element={<LoginPage />} />
      {/* 其他所有路径 → 已登录显示主应用，未登录显示空 */}
      <Route
        path="/*"
        element={isAuthenticated ? <App /> : null}
      />
    </Routes>
  )
}

// ==================== 应用路由器（根组件） ====================
// 包裹主题提供者和路由器，是整个应用的最外层
const AppRouter = () => {
  return (
    // ThemeProvider: 提供深色/浅色主题上下文
    <ThemeProvider>
      {/* Router: 哈希路由器，管理页面导航 */}
      <Router>
        {/* 应用内容（认证检查 + 路由分发） */}
        <AppContent />
        {/* Toaster: 全局消息提示（如"保存成功""操作失败"等通知） */}
        <Toaster
          position="bottom-center"
          theme="system"
          closeButton
          richColors
        />
      </Router>
    </ThemeProvider>
  )
}

// 导出根组件，供 main.tsx 渲染
export default AppRouter
