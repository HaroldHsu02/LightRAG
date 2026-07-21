/**
 * AppSettings.tsx - 应用设置弹出面板组件
 *
 * 【文件作用】
 * 本组件提供一个设置面板，包括语言选择和主题选择。
 * 点击色盘图标弹出，展开下拉选择项。
 *
 * 【什么是 Popover？】
 * Popover 是一个“悬浮小面板”组件，点击触发器时在其旁边弹出内容。
 */
import { useState, useCallback } from 'react'  // 状态、回调 Hook
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/Popover'  // 悬浮面板组件
import Button from '@/components/ui/Button'  // 通用按钮
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/Select'  // 下拉选择器组件
import { useSettingsStore } from '@/stores/settings'  // 设置状态仓库
import { PaletteIcon } from 'lucide-react'  // 色盘图标
import { useTranslation } from 'react-i18next'  // 国际化翻译 Hook
import { cn } from '@/lib/utils'  // 合并 CSS 类名的工具函数

// 组件 props 类型
interface AppSettingsProps {
  className?: string  // 可选的 CSS 类名
}

export default function AppSettings({ className }: AppSettingsProps) {
  const [opened, setOpened] = useState<boolean>(false)  // 面板是否打开
  const { t } = useTranslation()  // 获取翻译函数

  // 从全局设置仓库读取语言相关状态
  const language = useSettingsStore.use.language()
  const setLanguage = useSettingsStore.use.setLanguage()

  // 从全局设置仓库读取主题相关状态
  const theme = useSettingsStore.use.theme()
  const setTheme = useSettingsStore.use.setTheme()

  // 语言选择变化时的处理函数（将字符串断言为具体的语言类型）
  const handleLanguageChange = useCallback((value: string) => {
    setLanguage(value as 'en' | 'zh' | 'fr' | 'ar' | 'zh_TW' | 'ru' | 'ja' | 'de' | 'uk' | 'ko' | 'vi')
  }, [setLanguage])

  // 主题选择变化时的处理函数
  const handleThemeChange = useCallback((value: string) => {
    setTheme(value as 'light' | 'dark' | 'system')
  }, [setTheme])

  return (
    <Popover open={opened} onOpenChange={setOpened}>
      {/* 触发器：点击色盘按钮展开面板，asChild 表示将样式应用到子元素上而不是包一层额外标签 */}
      <PopoverTrigger asChild>
        <Button variant="ghost" size="icon" className={cn('h-9 w-9', className)}>
          <PaletteIcon className="h-5 w-5" />
        </Button>
      </PopoverTrigger>
      {/* 面板内容：向下弹出，右对齐 */}
      <PopoverContent side="bottom" align="end" className="w-56">
        <div className="flex flex-col gap-4">
          {/* 语言选择下拉框 - 支持 11 种语言 */}
          <div className="flex flex-col gap-2">
            <label className="text-sm font-medium">{t('settings.language')}</label>
            <Select value={language} onValueChange={handleLanguageChange}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="en">English</SelectItem>
                <SelectItem value="zh">中文</SelectItem>
                <SelectItem value="fr">Français</SelectItem>
                <SelectItem value="ar">العربية</SelectItem>
                <SelectItem value="zh_TW">繁體中文</SelectItem>
                <SelectItem value="ru">Русский</SelectItem>
                <SelectItem value="ja">日本語</SelectItem>
                <SelectItem value="de">Deutsch</SelectItem>
                <SelectItem value="uk">Українська</SelectItem>
                <SelectItem value="ko">한국어</SelectItem>
                <SelectItem value="vi">Tiếng Việt</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {/* 主题选择下拉框 - 浅色/深色/跟随系统 */}
          <div className="flex flex-col gap-2">
            <label className="text-sm font-medium">{t('settings.theme')}</label>
            <Select value={theme} onValueChange={handleThemeChange}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="light">{t('settings.light')}</SelectItem>
                <SelectItem value="dark">{t('settings.dark')}</SelectItem>
                <SelectItem value="system">{t('settings.system')}</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>
      </PopoverContent>
    </Popover>
  )
}
