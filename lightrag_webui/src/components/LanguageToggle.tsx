/**
 * LanguageToggle.tsx - 语言切换按钮组件
 *
 * 【文件作用】
 * 本组件提供一个按钮，点击就能在中文和英文之间切换。
 *
 * 【什么是 i18n？】
 * i18n 是“internationalization”（国际化）的简写。
 * react-i18next 库让应用支持多语言，根据当前语言显示对应的文字。
 */
import Button from '@/components/ui/Button'  // 通用按钮组件
import { useCallback } from 'react'  // 回调函数缓存 Hook
import { controlButtonVariant } from '@/lib/constants'  // 控制按钮的样式变体
import { useTranslation } from 'react-i18next'  // 国际化翻译 Hook
import { useSettingsStore } from '@/stores/settings'  // 设置状态仓库

/**
 * Component that toggles the language between English and Chinese.
 */
export default function LanguageToggle() {
  const { i18n } = useTranslation()  // i18n 实例，可用于切换语言
  const currentLanguage = i18n.language  // 当前语言代码（'en' 或 'zh'）
  const setLanguage = useSettingsStore.use.setLanguage()  // 保存语言选择到全局设置

  // 切换为英语：同时修改 i18n 当前语言和全局设置
  const setEnglish = useCallback(() => {
    i18n.changeLanguage('en')
    setLanguage('en')
  }, [i18n, setLanguage])

  // 切换为中文
  const setChinese = useCallback(() => {
    i18n.changeLanguage('zh')
    setLanguage('zh')
  }, [i18n, setLanguage])

  // 当前是中文时，显示“中”按钮（点击切换到英语）
  if (currentLanguage === 'zh') {
    return (
      <Button
        onClick={setEnglish}
        variant={controlButtonVariant}
        tooltip="Switch to English"
        size="icon"
        side="bottom"
      >
        中
      </Button>
    )
  }
  // 当前是英文时，显示“EN”按钮（点击切换到中文）
  return (
    <Button
      onClick={setChinese}
      variant={controlButtonVariant}
      tooltip="切换到中文"
      size="icon"
      side="bottom"
    >
      EN
    </Button>
  )
}
