/**
 * ThemeToggle.tsx - 主题切换按钮组件
 *
 * 【文件作用】
 * 本组件提供一个按钮，点击可在浅色与深色主题之间切换。
 * 根据当前主题显示不同图标（月亮/太阳）。
 */
import Button from '@/components/ui/Button'  // 通用按钮组件
import useTheme from '@/hooks/useTheme'  // 自定义 Hook：获取/修改主题
import { MoonIcon, SunIcon } from 'lucide-react'  // 月亮、太阳图标
import { useCallback } from 'react'  // 回调函数缓存 Hook
import { controlButtonVariant } from '@/lib/constants'  // 按钮样式变体
import { useTranslation } from 'react-i18next'  // 国际化翻译 Hook

/**
 * Component that toggles the theme between light and dark.
 */
export default function ThemeToggle() {
  const { theme, setTheme } = useTheme()  // 获取当前主题和修改主题的函数
  const setLight = useCallback(() => setTheme('light'), [setTheme])  // 切换为浅色
  const setDark = useCallback(() => setTheme('dark'), [setTheme])    // 切换为深色
  const { t } = useTranslation()  // 获取翻译函数

  // 当前是深色主题时，显示月亮图标（点击切换到浅色）
  if (theme === 'dark') {
    return (
      <Button
        onClick={setLight}
        variant={controlButtonVariant}
        tooltip={t('header.themeToggle.switchToLight')}
        size="icon"
        side="bottom"
      >
        <MoonIcon />
      </Button>
    )
  }
  // 当前是浅色主题时，显示太阳图标（点击切换到深色）
  return (
    <Button
      onClick={setDark}
      variant={controlButtonVariant}
      tooltip={t('header.themeToggle.switchToDark')}
      size="icon"
      side="bottom"
    >
      <SunIcon />
    </Button>
  )
}
