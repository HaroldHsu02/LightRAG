/**
 * SiteHeader.tsx - 网站顶部导航栏组件
 *
 * 【文件作用】
 * 这是页面顶部的导航栏，包含三部分：
 * - 左侧：网站 Logo 和自定义标题
 * - 中间：标签页导航（文档/知识图谱/检索/API）
 * - 右侧：版本号、GitHub 链接、设置、退出登录
 *
 * 【什么是导航栏？】
 * 导航栏是网站顶部固定的横条，用户通过它切换不同页面。
 */

// ==================== 导入组件和工具 ====================
import Button from '@/components/ui/Button'  // 按钮组件
import { SiteInfo, webuiPrefix } from '@/lib/constants'  // 网站信息和 URL 前缀
import AppSettings from '@/components/AppSettings'  // 应用设置组件
import { TabsList, TabsTrigger } from '@/components/ui/Tabs'  // 标签页组件
import { useSettingsStore } from '@/stores/settings'  // 设置 Store
import { useAuthStore } from '@/stores/state'  // 认证 Store
import { cn } from '@/lib/utils'  // 类名合并工具
import { useTranslation } from 'react-i18next'  // 国际化翻译
import { navigationService } from '@/services/navigation'  // 导航服务
import { ZapIcon, LogOutIcon } from 'lucide-react'  // 图标
import GithubIcon from '@/components/icons/GithubIcon'  // GitHub 图标
// 工具提示组件（鼠标悬停时显示提示文字）
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'

// 导航标签的属性类型定义
interface NavigationTabProps {
  value: string             // 标签页的值（如 "documents"）
  currentTab: string        // 当前激活的标签页
  children: React.ReactNode // 子元素（标签显示的文字）
}

// 单个导航标签组件
function NavigationTab({ value, currentTab, children }: NavigationTabProps) {
  return (
    <TabsTrigger
      value={value}
      // 当前标签高亮显示（绿色背景），其他标签悬停时变背景
      className={cn(
        'cursor-pointer px-2 py-1 transition-all',
        currentTab === value ? '!bg-emerald-400 !text-zinc-50' : 'hover:bg-background/60'
      )}
    >
      {children}
    </TabsTrigger>
  )
}

// 标签页导航组件（包含所有导航标签）
function TabsNavigation() {
  const currentTab = useSettingsStore.use.currentTab()  // 当前标签页
  const { t } = useTranslation()  // 翻译函数

  return (
    <div className="flex h-8 self-center">
      <TabsList className="h-full gap-2">
        {/* 文档标签 */}
        <NavigationTab value="documents" currentTab={currentTab}>
          {t('header.documents')}
        </NavigationTab>
        {/* 知识图谱标签 */}
        <NavigationTab value="knowledge-graph" currentTab={currentTab}>
          {t('header.knowledgeGraph')}
        </NavigationTab>
        {/* 检索标签 */}
        <NavigationTab value="retrieval" currentTab={currentTab}>
          {t('header.retrieval')}
        </NavigationTab>
        {/* API 标签 */}
        <NavigationTab value="api" currentTab={currentTab}>
          {t('header.api')}
        </NavigationTab>
      </TabsList>
    </div>
  )
}

// 网站头部主组件（默认导出）
export default function SiteHeader() {
  const { t } = useTranslation()  // 翻译函数
  // 从认证 Store 获取用户信息和版本信息
  const { isGuestMode, coreVersion, apiVersion, username, webuiTitle, webuiDescription } = useAuthStore()

  // 版本号显示文本（核心版本/API 版本）
  const versionDisplay = (coreVersion && apiVersion)
    ? `${coreVersion}/${apiVersion}`
    : null;

  // 检查前端是否需要重新构建（apiVersion 以警告符号结尾）
  const hasWarning = apiVersion?.endsWith('⚠️');
  // 版本工具提示文字
  const versionTooltip = hasWarning
    ? t('header.frontendNeedsRebuild')
    : versionDisplay ? `v${versionDisplay}` : '';

  // 退出登录处理函数：跳转到登录页
  const handleLogout = () => {
    navigationService.navigateToLogin();
  }

  return (
    // 头部容器：固定在顶部、背景模糊效果
    <header className="border-border/40 bg-background/95 supports-[backdrop-filter]:bg-background/60 sticky top-0 z-50 flex h-10 w-full border-b px-4 backdrop-blur">
      {/* 左侧：Logo + 自定义标题 */}
      <div className="min-w-[200px] w-auto flex items-center">
        <a href={webuiPrefix} className="flex items-center gap-2">
          {/* 闪电图标（绿色） */}
          <ZapIcon className="size-4 text-emerald-400" aria-hidden="true" />
          {/* 网站名称 */}
          <span className="font-bold md:inline-block">{SiteInfo.name}</span>
        </a>
        {/* 如果有自定义标题，显示在名称后面 */}
        {webuiTitle && (
          <div className="flex items-center">
            <span className="mx-1 text-xs text-gray-500 dark:text-gray-400">|</span>
            {/* 工具提示：悬停显示自定义描述 */}
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="font-medium text-sm cursor-default">
                    {webuiTitle}
                  </span>
                </TooltipTrigger>
                {webuiDescription && (
                  <TooltipContent side="bottom">
                    {webuiDescription}
                  </TooltipContent>
                )}
              </Tooltip>
            </TooltipProvider>
          </div>
        )}
      </div>

      {/* 中间：标签页导航 + 访客模式标识 */}
      <div className="flex h-10 flex-1 items-center justify-center">
        <TabsNavigation />
        {/* 访客模式时显示黄色标识 */}
        {isGuestMode && (
          <div className="ml-2 self-center px-2 py-1 text-xs bg-amber-100 text-amber-800 dark:bg-amber-900 dark:text-amber-200 rounded-md">
            {t('login.guestMode', 'Guest Mode')}
          </div>
        )}
      </div>

      {/* 右侧：版本号 + GitHub + 设置 + 退出 */}
      <nav className="w-[200px] flex items-center justify-end">
        <div className="flex items-center gap-2">
          {/* 版本号（带工具提示） */}
          {versionDisplay && (
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="text-xs text-gray-500 dark:text-gray-400 mr-1 cursor-default">
                    v{versionDisplay}
                  </span>
                </TooltipTrigger>
                <TooltipContent side="bottom">
                  {versionTooltip}
                </TooltipContent>
              </Tooltip>
            </TooltipProvider>
          )}
          {/* GitHub 仓库链接 */}
          <Button variant="ghost" size="icon" side="bottom" tooltip={t('header.projectRepository')}>
            <a href={SiteInfo.github} target="_blank" rel="noopener noreferrer">
              <GithubIcon className="size-4" />
            </a>
          </Button>
          {/* 应用设置按钮 */}
          <AppSettings />
          {/* 非访客模式时显示退出登录按钮 */}
          {!isGuestMode && (
            <Button
              variant="ghost"
              size="icon"
              side="bottom"
              tooltip={`${t('header.logout')} (${username})`}
              onClick={handleLogout}
            >
              <LogOutIcon className="size-4" aria-hidden="true" />
            </Button>
          )}
        </div>
      </nav>
    </header>
  )
}
