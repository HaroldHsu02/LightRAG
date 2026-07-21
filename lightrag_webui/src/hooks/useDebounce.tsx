/**
 * useDebounce.tsx - 防抖钩子
 *
 * 【文件作用】
 * 提供一个"防抖"功能的 React 钩子。
 *
 * 【什么是防抖？】
 * 防抖是一种性能优化技术：当值频繁变化时，
 * 只在最后一次变化后等待一段时间才真正更新。
 * 例如：用户在搜索框输入时，不是每按一个键就发请求，
 * 而是等用户停止输入 300ms 后才发一次请求。
 *
 * 【泛型 <T>】
 * T 是"类型参数"，让这个钩子可以用于任何类型的值。
 * 如 useDebounce<string>("hello", 300) 或 useDebounce<number>(42, 500)。
 */
import { useState, useEffect } from 'react'

// 防抖钩子：接收一个值和延迟时间，返回"稳定后"的值
// 参数：
//   value - 需要防抖的值（可能频繁变化）
//   delay - 延迟时间（毫秒），最后一次变化后等待这么久才更新
// 返回值：防抖后的值（只在值稳定 delay 毫秒后才更新）
export function useDebounce<T>(value: T, delay: number): T {
  // 存储防抖后的值（初始为传入的 value）
  const [debouncedValue, setDebouncedValue] = useState<T>(value)

  // 每当 value 或 delay 变化时，设置一个延迟定时器
  useEffect(() => {
    // delay 毫秒后更新防抖值
    const timer = setTimeout(() => {
      setDebouncedValue(value)
    }, delay)

    // 清理函数：如果 value 在 delay 内又变了，
    // 清除上一个定时器（重新开始计时）
    return () => {
      clearTimeout(timer)
    }
  }, [value, delay])  // 依赖：value 或 delay 变化时重新执行

  return debouncedValue  // 返回防抖后的值
}
