/**
 * TabVisibilityProvider.tsx - 标签页可见性上下文提供器
 *
 * 【文件作用】
 * 本组件管理应用中各个标签页的可见性状态。
 * 通过 React Context 让所有子组件都能访问当前标签页信息。
 *
 * 【什么是 Context？】
 * Context 是 React 的"全局状态传递"机制。
 * 普通情况下，数据只能从父组件传给子组件（逐层传递）。
 * Context 允许跨层级传递数据，无需逐层传递 props。
 *
 * 【什么是 Provider？】
 * Provider 是 Context 的"提供者"，
 * 它包裹子组件，让所有子组件都能访问 Context 中的数据。
 */

// 导入 React 核心 Hook：
// - useState: 状态 Hook
// - useEffect: 副作用 Hook
// - useMemo: 缓存计算结果
import React, { useState, useEffect, useMemo } from 'react';
// 导入标签页可见性 Context 对象
import { TabVisibilityContext } from './context';
// 导入 Context 类型定义
import { TabVisibilityContextType } from './types';
// 导入设置 Store（获取当前标签页）
import { useSettingsStore } from '@/stores/settings';

// 定义组件 Props 类型（children 是子组件）
interface TabVisibilityProviderProps {
  children: React.ReactNode;
}

/**
 * 标签页可见性 Context 提供器组件
 * 管理整个应用中标签页的可见性状态
 */
export const TabVisibilityProvider: React.FC<TabVisibilityProviderProps> = ({ children }) => {
  // 从设置 Store 获取当前标签页
  const currentTab = useSettingsStore.use.currentTab();

  // Initialize visibility state with all tabs visible
  const [visibleTabs, setVisibleTabs] = useState<Record<string, boolean>>(() => ({
    'documents': true,
    'knowledge-graph': true,
    'retrieval': true,
    'api': true
  }));

  // Keep all tabs visible because we use CSS to control TAB visibility instead of React.
  // TabContent sets its tab to false on unmount (cleanup); this effect resets them to true
  // whenever the current tab changes, acting as a safety net against stale false values.
  useEffect(() => {
    const timer = setTimeout(() => setVisibleTabs((prev) => ({
      ...prev,
      'documents': true,
      'knowledge-graph': true,
      'retrieval': true,
      'api': true
    })), 0)
    return () => clearTimeout(timer)
  }, [currentTab]);

  // Create the context value with memoization to prevent unnecessary re-renders
  const contextValue = useMemo<TabVisibilityContextType>(
    () => ({
      visibleTabs,
      setTabVisibility: (tabId: string, isVisible: boolean) => {
        setVisibleTabs((prev) => ({
          ...prev,
          [tabId]: isVisible,
        }));
      },
      isTabVisible: (tabId: string) => !!visibleTabs[tabId],
    }),
    [visibleTabs]
  );

  return (
    <TabVisibilityContext.Provider value={contextValue}>
      {children}
    </TabVisibilityContext.Provider>
  );
};

export default TabVisibilityProvider;
