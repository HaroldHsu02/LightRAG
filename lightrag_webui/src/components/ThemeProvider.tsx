/**
 * ThemeProvider.tsx - 主题提供器组件
 *
 * 【文件作用】
 * 本组件负责管理整个应用的主题（浅色/深色/跟随系统），
 * 并将主题状态通过 React Context 提供给所有子组件。
 *
 * 【什么是 React Context？】
 * Context 是 React 提供的一种“全局共享数据”的方式。
 * 不需要一层层传递 props，任何子组件都可以直接读取 Context 里的数据。
 *
 * 【什么是 useEffect？】
 * useEffect 是 React Hook，用于在组件渲染后执行副作用（如修改 DOM、订阅事件）。
 * 依赖数组（如 [theme]）中的值变化时，会重新执行这个副作用函数。
 */
import { createContext, useEffect } from 'react'  // React 核心：创建上下文、副作用 Hook
import { Theme, useSettingsStore } from '@/stores/settings'  // 主题类型和设置状态仓库

// ThemeProvider 组件的 props 类型：接收子组件
type ThemeProviderProps = {
  children: React.ReactNode
}

// Context 中存储的状态类型：当前主题 + 修改主题的函数
type ThemeProviderState = {
  theme: Theme
  setTheme: (theme: Theme) => void
}

// 初始状态：默认跟随系统，setTheme 是空函数（占位符）
const initialState: ThemeProviderState = {
  theme: 'system',
  setTheme: () => null
}

// 创建主题 Context，默认值为 initialState
const ThemeProviderContext = createContext<ThemeProviderState>(initialState)

/**
 * Component that provides the theme state and setter function to its children.
 */
export default function ThemeProvider({ children, ...props }: ThemeProviderProps) {
  // 从全局状态仓库读取当前主题和修改主题的函数
  const theme = useSettingsStore.use.theme()
  const setTheme = useSettingsStore.use.setTheme()

  // 当主题变化时，更新 HTML 根元素的 CSS 类名（light/dark）
  // Tailwind CSS 根据这个类名来切换深色/浅色样式
  useEffect(() => {
    const root = window.document.documentElement  // <html> 元素
    root.classList.remove('light', 'dark')  // 先移除旧的主题类

    if (theme === 'system') {
      // 跟随系统：检测系统是否为深色模式
      const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)')
      // 当系统主题变化时的处理函数
      const handleChange = (e: MediaQueryListEvent) => {
        root.classList.remove('light', 'dark')
        root.classList.add(e.matches ? 'dark' : 'light')
      }

      // 立即应用当前系统主题
      root.classList.add(mediaQuery.matches ? 'dark' : 'light')
      // 监听系统主题变化事件
      mediaQuery.addEventListener('change', handleChange)

      // 清理函数：组件卸载或依赖变化时移除监听器（避免内存泄漏）
      return () => mediaQuery.removeEventListener('change', handleChange)
    } else {
      // 用户手动指定了主题（light 或 dark），直接应用
      root.classList.add(theme)
    }
  }, [theme])  // 依赖数组：theme 变化时重新执行

  // 构造要提供给子组件的 Context 值
  const value = {
    theme,
    setTheme
  }

  // 用 Provider 包裹子组件，让所有子组件都能访问 theme 和 setTheme
  return (
    <ThemeProviderContext.Provider {...props} value={value}>
      {children}
    </ThemeProviderContext.Provider>
  )
}

// 导出 Context，供 useTheme Hook 使用
export { ThemeProviderContext }
