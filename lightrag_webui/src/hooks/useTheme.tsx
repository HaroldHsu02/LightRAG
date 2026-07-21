/**
 * useTheme.tsx - 主题 Hook
 *
 * 【文件作用】
 * 本文件提供一个自定义 Hook，用于获取当前主题设置。
 *
 * 【什么是自定义 Hook？】
 * 自定义 Hook 是以 "use" 开头的函数，
 * 它封装了可复用的状态逻辑。
 * 任何组件都可以调用它来获取主题信息。
 *
 * 【返回值】
 * 返回主题上下文，包含：
 * - theme: 当前主题（'light' | 'dark'）
 * - setTheme: 设置主题的函数
 */

// 导入 useContext Hook - 用于读取 Context 的值
import { useContext } from 'react'
// 导入主题提供器的 Context 对象
import { ThemeProviderContext } from '@/components/ThemeProvider'

/**
 * 获取当前主题设置的 Hook
 * 必须在 ThemeProvider 内部使用
 */
const useTheme = () => {
  // 从 Context 中获取主题值
  const context = useContext(ThemeProviderContext)

  // 如果在 ThemeProvider 外部使用，抛出错误
  if (context === undefined) throw new Error('useTheme must be used within a ThemeProvider')

  return context
}

export default useTheme
