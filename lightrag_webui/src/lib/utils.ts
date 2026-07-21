/**
 * utils.ts - 前端通用工具函数
 *
 * 【文件作用】
 * 本文件提供前端应用的各种通用工具函数：
 * - cn(): 合并 CSS 类名（支持 Tailwind CSS）
 * - randomColor(): 生成随机颜色
 * - 其他实用工具
 *
 * 【什么是 Tailwind CSS？】
 * Tailwind 是一种“实用优先”的 CSS 框架，
 * 用类名直接描述样式，如 "text-red-500" 表示红色文字。
 */

// 导入 clsx - 条件性合并类名
import { clsx, type ClassValue } from 'clsx'
// 导入 tailwind-merge - 智能合并 Tailwind 类名（解决冲突）
import { twMerge } from 'tailwind-merge'
// 导入 Zustand 类型
import { StoreApi, UseBoundStore } from 'zustand'

/**
 * 合并 CSS 类名（支持条件性类名和 Tailwind 冲突解决）
 * 例如: cn('px-2', isActive && 'bg-blue-500', 'px-4') => 'bg-blue-500 px-4'
 */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/**
 * 生成随机十六进制颜色（如 "#a3f2c1"）
 * 用于图谱节点的随机着色
 */
export function randomColor() {
  const digits = '0123456789abcdef'  // 十六进制字符
  let code = '#'                      // 颜色以 # 开头
  for (let i = 0; i < 6; i++) {       // 生成 6 位十六进制数
    code += digits.charAt(Math.floor(Math.random() * 16))
  }
  return code
}

export function errorMessage(error: any) {
  return error instanceof Error ? error.message : `${error}`
}

/**
 * Creates a throttled function that limits how often the original function can be called
 * @param fn The function to throttle
 * @param delay The delay in milliseconds
 * @returns A throttled version of the function
 */
export function throttle<T extends (...args: any[]) => any>(fn: T, delay: number): (...args: Parameters<T>) => void {
  let lastCall = 0
  let timeoutId: ReturnType<typeof setTimeout> | null = null

  return function(this: any, ...args: Parameters<T>) {
    const now = Date.now()
    const remaining = delay - (now - lastCall)

    if (remaining <= 0) {
      // If enough time has passed, execute the function immediately
      if (timeoutId) {
        clearTimeout(timeoutId)
        timeoutId = null
      }
      lastCall = now
      fn.apply(this, args)
    } else if (!timeoutId) {
      // If not enough time has passed, set a timeout to execute after the remaining time
      timeoutId = setTimeout(() => {
        lastCall = Date.now()
        timeoutId = null
        fn.apply(this, args)
      }, remaining)
    }
  }
}

type WithSelectors<S> = S extends { getState: () => infer T }
  ? S & { use: { [K in keyof T]: () => T[K] } }
  : never

export const createSelectors = <S extends UseBoundStore<StoreApi<object>>>(_store: S) => {
  const store = _store as WithSelectors<typeof _store>
  store.use = {}
  for (const k of Object.keys(store.getState())) {
    ;(store.use as any)[k] = () => store((s) => s[k as keyof typeof s])
  }

  return store
}
