/**
 * ApiKeyAlert.tsx - API 密钥提醒弹框组件
 *
 * 【文件作用】
 * 当后端需要 API 密钥但前端没有提供或提供错误时，
 * 弹出这个对话框让用户输入正确的 API 密钥。
 *
 * 【什么是 useCallback？】
 * useCallback 用于缓存函数，避免每次组件重新渲染时都创建新函数。
 * 只有当依赖数组中的值变化时，才会重新创建函数。
 */
import { useState, useCallback, useEffect } from 'react'  // React 状态、回调、副作用 Hook
import { useTranslation } from 'react-i18next'  // 国际化翻译 Hook
import {
  AlertDialog,             // 弹框容器
  AlertDialogContent,      // 弹框内容区
  AlertDialogDescription,  // 弹框描述文字
  AlertDialogHeader,       // 弹框标题区
  AlertDialogTitle         // 弹框标题
} from '@/components/ui/AlertDialog'
import Button from '@/components/ui/Button'  // 通用按钮组件
import Input from '@/components/ui/Input'    // 通用输入框组件
import { useSettingsStore } from '@/stores/settings'  // 设置状态仓库（存储 API 密钥）
import { useBackendState } from '@/stores/state'  // 后端状态仓库（存储错误信息）
import { InvalidApiKeyError, RequireApiKeError } from '@/api/lightrag'  // 错误常量

// 组件 props 类型定义
interface ApiKeyAlertProps {
  open: boolean;  // 弹框是否打开
  onOpenChange: (open: boolean) => void;  // 弹框开关变化时的回调
}

const ApiKeyAlert = ({ open: opened, onOpenChange: setOpened }: ApiKeyAlertProps) => {
  const { t } = useTranslation()  // 获取翻译函数
  const apiKey = useSettingsStore.use.apiKey()  // 从设置仓库读取当前已存的 API 密钥
  // 本地状态：临时存储用户输入的密钥（未保存前的草稿）
  const [tempApiKey, setTempApiKey] = useState<string>(apiKey || '')
  const message = useBackendState.use.message()  // 获取后端返回的错误信息

  // 当弹框打开或 apiKey 变化时，同步草稿输入框与最新的存储值
  useEffect(() => {
    // 使用 setTimeout(0) 延迟执行，避免时序问题
    const timer = setTimeout(() => setTempApiKey(apiKey || ''), 0)
    return () => clearTimeout(timer)  // 清理定时器
  }, [apiKey, opened])

  // 当后端返回错误消息时，判断是否是密钥相关错误，是则自动弹出本弹框
  useEffect(() => {
    if (message) {
      if (message.includes(InvalidApiKeyError) || message.includes(RequireApiKeError)) {
        setOpened(true)  // 打开弹框，提醒用户输入/修改密钥
      }
    }
  }, [message, setOpened])

  // 保存密钥：将草稿写入全局设置仓库，关闭弹框
  const setApiKey = useCallback(() => {
    useSettingsStore.setState({ apiKey: tempApiKey || null })
    setOpened(false)
  }, [tempApiKey, setOpened])

  // 输入框内容变化时的处理函数
  const handleTempApiKeyChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      setTempApiKey(e.target.value)
    },
    [setTempApiKey]
  )

  return (
    <AlertDialog open={opened} onOpenChange={setOpened}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t('apiKeyAlert.title')}</AlertDialogTitle>
          <AlertDialogDescription>
            {t('apiKeyAlert.description')}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex flex-col gap-4">
          {/* 输入表单：阻止默认的表单提交行为（不刷新页面） */}
          <form className="flex gap-2" onSubmit={(e) => e.preventDefault()}>
            <Input
              type="password"  // 密码框：输入内容不可见
              value={tempApiKey}
              onChange={handleTempApiKeyChange}
              placeholder={t('apiKeyAlert.placeholder')}
              className="max-h-full w-full min-w-0"
              autoComplete="off"  // 关闭浏览器自动完成
            />

            <Button onClick={setApiKey} variant="outline" size="sm">
              {t('apiKeyAlert.save')}
            </Button>
          </form>
          {/* 有错误信息时显示红色提醒文字 */}
          {message && (
            <div className="text-sm text-red-500">
              {message}
            </div>
          )}
        </div>
      </AlertDialogContent>
    </AlertDialog>
  )
}

export default ApiKeyAlert
