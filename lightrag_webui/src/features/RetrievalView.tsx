/**
 * RetrievalView.tsx - 检索（查询）视图组件
 *
 * 【文件作用】
 * 这是"检索"标签页的核心组件，提供一个类似聊天界面的查询窗口：
 * 用户输入问题 → 发送给后端 RAG 引擎 → 显示 AI 回答。
 * 支持流式输出（逐字显示）、思维链（COT）、LaTeX 公式、Mermaid 图表等。
 *
 * 【什么是 RAG 检索？】
 * RAG（检索增强生成）先从知识图谱/向量库检索相关信息，
 * 再把信息交给大语言模型生成回答。这个组件就是发起查询、展示结果的界面。
 *
 * 【查询模式】
 * - naive: 纯向量检索（不用知识图谱）
 * - local: 聚焦特定实体的局部检索
 * - global: 基于社区/摘要的全局检索
 * - hybrid: 局部 + 全局混合
 * - mix: 知识图谱 + 向量检索融合
 * - bypass: 绕过检索直接问大模型
 */

// ==================== 导入 UI 基础组件 ====================
import Textarea from '@/components/ui/Textarea'  // 多行文本输入框
import Input from '@/components/ui/Input'        // 单行输入框
import Button from '@/components/ui/Button'      // 按钮
// ==================== 导入 React Hook 和工具 ====================
import { useCallback, useEffect, useRef, useState } from 'react'
import { throttle } from '@/lib/utils'           // 节流函数（限制函数调用频率）
// 查询 API：普通查询 和 流式查询
import { queryText, queryTextStream } from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'       // 提取错误消息的工具
import { useSettingsStore } from '@/stores/settings'  // 设置 Store
import { useDebounce } from '@/hooks/useDebounce'     // 防抖 Hook（延迟执行）
import QuerySettings from '@/components/retrieval/QuerySettings'  // 查询设置面板
// 聊天消息组件及其类型
import { ChatMessage, MessageWithError } from '@/components/retrieval/ChatMessage'
// 图标：清除、发送、复制、停止
import { EraserIcon, SendIcon, CopyIcon, SquareIcon } from 'lucide-react'
import { useTranslation } from 'react-i18next'   // 国际化翻译 Hook
import { toast } from 'sonner'                   // 轻提示通知库
import { copyToClipboard } from '@/utils/clipboard'  // 复制到剪贴板工具
import type { QueryMode } from '@/api/lightrag'  // 查询模式类型

// 生成唯一 ID 的辅助函数（兼容不同浏览器）
const generateUniqueId = () => {
  // 如果浏览器支持 crypto.randomUUID()，就用它生成标准 UUID
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  // 否则退化为"时间戳 + 随机字符串"，兼容不支持 crypto.randomUUID 的浏览器
  return `id-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`;
};

// LaTeX 公式完整性检测函数
// 【什么是 LaTeX？】
// LaTeX 是一种数学公式排版语法，如 $E=mc^2$（行内）或 $$...$$（块级）。
// 流式输出时公式可能只输出一半，这个函数检测公式是否闭合完整。
const detectLatexCompleteness = (content: string): boolean => {
  // 检查未闭合的块级 LaTeX 公式（$$...$$）
  const blockLatexMatches = content.match(/\$\$/g) || []  // 找出所有 $$ 标记
  const hasUnclosedBlock = blockLatexMatches.length % 2 !== 0  // 奇数个说明有未闭合

  // 检查未闭合的行内 LaTeX 公式（$...$，但不是 $$）
  // 先移除所有块级公式避免干扰
  const contentWithoutBlocks = content.replace(/\$\$[\s\S]*?\$\$/g, '')
  // 匹配单个 $（前后都不是 $）
  const inlineLatexMatches = contentWithoutBlocks.match(/(?<!\$)\$(?!\$)/g) || []
  const hasUnclosedInline = inlineLatexMatches.length % 2 !== 0  // 奇数个说明未闭合

  // 没有未闭合公式时，LaTeX 才算完整
  return !hasUnclosedBlock && !hasUnclosedInline
}

// 健壮的 COT 解析函数，处理多个 think 块和边界情况
// 【什么是 COT（Chain of Thought，思维链）？】
// 有些大模型会先输出"思考过程"（包在 <think>...</think> 里），
// 再输出最终答案。这个函数把思考内容和最终答案分离开。
const parseCOTContent = (content: string) => {
  const thinkStartTag = '<think>'   // 思考块开始标签
  const thinkEndTag = '</think>'    // 思考块结束标签

  // 找出所有 <think> 和 </think> 标签的位置
  const startMatches: number[] = []  // 所有开始标签的位置
  const endMatches: number[] = []    // 所有结束标签的位置

  // 循环查找所有 <think> 的位置
  let startIndex = 0
  while ((startIndex = content.indexOf(thinkStartTag, startIndex)) !== -1) {
    startMatches.push(startIndex)
    startIndex += thinkStartTag.length
  }

  // 循环查找所有 </think> 的位置
  let endIndex = 0
  while ((endIndex = content.indexOf(thinkEndTag, endIndex)) !== -1) {
    endMatches.push(endIndex)
    endIndex += thinkEndTag.length
  }

  // 分析 COT 状态
  const hasThinkStart = startMatches.length > 0  // 是否有开始标签
  const hasThinkEnd = endMatches.length > 0      // 是否有结束标签
  // 开始标签多于结束标签 → 正在思考中（思考块还没闭合）
  const isThinking = hasThinkStart && (startMatches.length > endMatches.length)

  let thinkingContent = ''        // 思考过程内容
  let displayContent = content    // 最终显示内容（默认为全部内容）

  if (hasThinkStart) {
    if (hasThinkEnd && startMatches.length === endMatches.length) {
      // 思考块完整：提取最后一个完整的思考内容
      const lastStartIndex = startMatches[startMatches.length - 1]
      const lastEndIndex = endMatches[endMatches.length - 1]

      if (lastEndIndex > lastStartIndex) {
        // 提取思考块内部的文字
        thinkingContent = content.substring(
          lastStartIndex + thinkStartTag.length,
          lastEndIndex
        ).trim()

        // 移除所有思考块，只保留最终显示内容
        displayContent = content.substring(lastEndIndex + thinkEndTag.length).trim()
      }
    } else if (isThinking) {
      // 正在思考中：提取当前思考内容（还未闭合）
      const lastStartIndex = startMatches[startMatches.length - 1]
      thinkingContent = content.substring(lastStartIndex + thinkStartTag.length)
      displayContent = ''  // 思考中时不显示最终内容
    }
  }

  // 返回解析结果
  return {
    isThinking,        // 是否正在思考
    thinkingContent,   // 思考过程内容
    displayContent,    // 最终显示内容
    hasValidThinkBlock: hasThinkStart && hasThinkEnd && startMatches.length === endMatches.length  // 是否有有效思考块
  }
}

// 检索视图主组件（默认导出）
export default function RetrievalView() {
  const { t } = useTranslation()  // 获取翻译函数（多语言支持）
  // 获取当前标签页，判断本标签页是否激活（用于性能优化）
  const currentTab = useSettingsStore.use.currentTab()
  const isRetrievalTabActive = currentTab === 'retrieval'  // 是否在检索标签页

  // 聊天消息列表状态（初始值从历史记录加载）
  // 【useState 初始值函数】
  // useState(() => {...}) 传入函数，只在首次渲染时执行一次（懒初始化）。
  const [messages, setMessages] = useState<MessageWithError[]>(() => {
    try {
      // 从设置 Store 读取检索历史记录
      const history = useSettingsStore.getState().retrievalHistory || []
      // 确保历史中的每条消息都有唯一 ID 和 mermaid 渲染状态
      return history.map((msg, index) => {
        try {
          const msgWithError = msg as MessageWithError // 类型转换以访问潜在属性
          return {
            ...msg,  // 展开原有消息字段
            id: msgWithError.id || `hist-${Date.now()}-${index}`, // 缺少 ID 则补充
            mermaidRendered: msgWithError.mermaidRendered ?? true, // 历史 mermaid 视为已渲染
            latexRendered: msgWithError.latexRendered ?? true // 历史 LaTeX 视为已渲染
          }
        } catch (error) {
          console.error('Error processing message:', error)
          // 出错时返回一条默认错误消息
          return {
            role: 'system',
            content: 'Error loading message',
            id: `error-${Date.now()}-${index}`,
            isError: true,
            mermaidRendered: true
          }
        }
      })
    } catch (error) {
      console.error('Error loading history:', error)
      return [] // 加载历史出错时返回空数组
    }
  })
  const [inputValue, setInputValue] = useState('')      // 输入框内容
  const [isLoading, setIsLoading] = useState(false)     // 是否正在加载（查询中）
  // 查询刚开始后短暂禁用停止按钮，避免快速双击发送按钮
  // （发送按钮会在同一位置变成停止按钮）意外中止刚启动的查询。
  const [stopDisabled, setStopDisabled] = useState(false)
  const stopCooldownTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)  // 冷却定时器引用
  const [inputError, setInputError] = useState('') // 输入框错误消息
  const inputRef = useRef<HTMLInputElement | HTMLTextAreaElement>(null)  // 输入框 DOM 引用

  // 智能切换逻辑：单行用 Input，多行用 Textarea
  const hasMultipleLines = inputValue.includes('\n')  // 输入是否包含换行符

  // 智能切换的增强事件处理器
  const handleChange = useCallback((e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    setInputValue(e.target.value)      // 更新输入值
    if (inputError) setInputError('')  // 有输入时清除错误提示
  }, [inputError])

  // 统一的文本域高度调整函数（随内容自动伸缩）
  const adjustTextareaHeight = useCallback((element: HTMLTextAreaElement) => {
    requestAnimationFrame(() => {
      element.style.height = 'auto'  // 先重置高度
      // 高度不超过 120px（超过则出现滚动条）
      element.style.height = Math.min(element.scrollHeight, 120) + 'px'
    })
  }, [])

  // 滚动到底部函数——恢复平滑滚动并更好处理
  const scrollToBottom = useCallback(() => {
    // 设置标志，表示这是程序触发的滚动（而非用户手动滚动）
    programmaticScrollRef.current = true
    // 使用 requestAnimationFrame 提升性能（在下次绘制前执行）
    requestAnimationFrame(() => {
      if (messagesEndRef.current) {
        // 滚动到消息列表末尾
        messagesEndRef.current.scrollIntoView({ behavior: 'auto' })
      }
    })
  }, [])

  // 提交查询的核心函数（点击发送按钮或按回车时触发）
  const handleSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault()  // 阻止表单默认提交行为（避免页面刷新）
      // 输入为空或正在加载时不处理
      if (!inputValue.trim() || isLoading) return

      // 解析查询模式前缀（如 "/hybrid 什么是量子计算"）
      const allowedModes: QueryMode[] = ['naive', 'local', 'global', 'hybrid', 'mix', 'bypass']
      // 正则匹配：以 / 开头的模式名 + 空格 + 实际查询内容
      const prefixMatch = inputValue.match(/^\/(\w+)\s+([\s\S]+)/)
      let modeOverride: QueryMode | undefined = undefined  // 模式覆盖值
      let actualQuery = inputValue  // 实际查询文本

      // 如果输入以斜杠开头，但不匹配有效前缀模式，视为错误
      if (/^\/\S+/.test(inputValue) && !prefixMatch) {
        setInputError(t('retrievePanel.retrieval.queryModePrefixInvalid'))
        return
      }

      if (prefixMatch) {
        const mode = prefixMatch[1] as QueryMode  // 提取模式名
        const query = prefixMatch[2]              // 提取查询内容
        // 模式不在允许列表中，报错
        if (!allowedModes.includes(mode)) {
          setInputError(
            t('retrievePanel.retrieval.queryModeError', {
              modes: 'naive, local, global, hybrid, mix, bypass',
            })
          )
          return
        }
        modeOverride = mode
        actualQuery = query
      }

      // 清除错误消息
      setInputError('')

      // 重置新查询的思考计时器状态，避免混淆
      thinkingStartTime.current = null
      thinkingProcessed.current = false

      // 创建消息对象
      // 把原始输入（含前缀）存在 userMessage.content 中用于显示
      const userMessage: MessageWithError = {
        id: generateUniqueId(), // 使用浏览器兼容的 ID 生成
        content: inputValue,
        role: 'user'  // 用户消息
      }

      // 助手（AI）消息初始为空，等待流式填充
      const assistantMessage: MessageWithError = {
        id: generateUniqueId(), // 使用浏览器兼容的 ID 生成
        content: '',
        role: 'assistant',  // 助手消息
        mermaidRendered: false,
        latexRendered: false,      // 显式初始化为 false
        thinkingTime: null,        // 显式初始化为 null
        thinkingContent: undefined, // 显式初始化为 undefined
        displayContent: undefined,  // 显式初始化为 undefined
        isThinking: false          // 显式初始化为 false
      }

      const prevMessages = [...messages]  // 复制当前消息列表

      // 创建一个中止控制器，让用户可以通过停止按钮终止本次查询。
      // 【什么是 AbortController？】
      // AbortController 是浏览器提供的用来取消 fetch 请求的对象，
      // 调用 controller.abort() 就能中断正在进行的网络请求。
      const controller = new AbortController()
      abortControllerRef.current = controller  // 保存控制器引用供停止按钮使用
      activeAssistantIdRef.current = assistantMessage.id  // 记录当前活动的助手消息 ID

      // 把用户消息和助手消息添加到聊天框
      setMessages([...prevMessages, userMessage, assistantMessage])

      // 重置新查询的滚动跟随状态
      shouldFollowScrollRef.current = true
      // 设置标志，表示正在接收响应
      isReceivingResponseRef.current = true

      // 消息渲染后强制滚动到底部
      setTimeout(() => {
        scrollToBottom()
      }, 0)

      // 清空输入框并设置加载状态
      setInputValue('')
      setIsLoading(true)
      // 短暂禁用停止按钮一个冷却期，避免快速双击发送按钮
      // 立即中止本次查询。同步设置（与 setIsLoading 同一批次），
      // 使停止按钮在首次绘制时就已禁用，不留可点击的空隙。
      setStopDisabled(true)
      if (stopCooldownTimerRef.current) clearTimeout(stopCooldownTimerRef.current)
      stopCooldownTimerRef.current = setTimeout(() => setStopDisabled(false), 500)

      // 清空输入后把输入框高度重置为最小值
      if (inputRef.current) {
        if ('style' in inputRef.current) {
          inputRef.current.style.height = '40px'
        }
      }

      // 创建一个更新助手消息的函数（流式输出时反复调用）
      const updateAssistantMessage = (chunk: string, isError?: boolean) => {
        assistantMessage.content += chunk  // 追加分块内容

        // 首次出现 think 标签时启动思考计时器
        if (assistantMessage.content.includes('<think>') && !thinkingStartTime.current) {
          thinkingStartTime.current = Date.now()
        }

        // 使用新的健壮 COT 解析函数
        const cotResult = parseCOTContent(assistantMessage.content)

        // 更新思考状态
        assistantMessage.isThinking = cotResult.isThinking

        // 思考完成时只计算一次时间并提取思考内容
        if (cotResult.hasValidThinkBlock && !thinkingProcessed.current) {
          if (thinkingStartTime.current && !assistantMessage.thinkingTime) {
            const duration = (Date.now() - thinkingStartTime.current) / 1000  // 转为秒
            assistantMessage.thinkingTime = parseFloat(duration.toFixed(2))  // 保留两位小数
          }
          thinkingProcessed.current = true  // 标记已处理
        }

        // 根据解析结果更新内容
        assistantMessage.thinkingContent = cotResult.thinkingContent
        // 只有不在思考状态时才退化为完整内容。
        if (cotResult.isThinking) {
          assistantMessage.displayContent = ''  // 思考中不显示最终内容
        } else {
          assistantMessage.displayContent = cotResult.displayContent || assistantMessage.content
        }

        // 检测助手消息是否包含完整的 mermaid 代码块
        // 简单启发式：查找 ```mermaid ... ```
        const mermaidBlockRegex = /```mermaid\s+([\s\S]+?)```/g
        let mermaidRendered = false
        let match
        while ((match = mermaidBlockRegex.exec(assistantMessage.content)) !== null) {
          // 如果代码块不太短，就认为它完整了
          if (match[1] && match[1].trim().length > 10) {
            mermaidRendered = true
            break
          }
        }
        assistantMessage.mermaidRendered = mermaidRendered

        // 检测助手消息是否包含完整的 LaTeX 公式
        const latexRendered = detectLatexCompleteness(assistantMessage.content)
        assistantMessage.latexRendered = latexRendered

        // 单次统一更新，避免竞态条件
        // 【什么是竞态条件？】
        // 多次快速更新状态可能导致后一次覆盖前一次，
        // 把所有属性合并到一次 setMessages 调用中可避免这个问题。
        setMessages((prev) => {
          const newMessages = [...prev]
          const lastMessage = newMessages[newMessages.length - 1]
          if (lastMessage && lastMessage.id === assistantMessage.id) {
            // 一次性更新所有属性以保持一致性
            Object.assign(lastMessage, {
              content: assistantMessage.content,
              thinkingContent: assistantMessage.thinkingContent,
              displayContent: assistantMessage.displayContent,
              isThinking: assistantMessage.isThinking,
              isError: isError,
              mermaidRendered: assistantMessage.mermaidRendered,
              latexRendered: assistantMessage.latexRendered,
              thinkingTime: assistantMessage.thinkingTime
            })
          }
          return newMessages
        })

        // 更新内容后，如果启用了自动滚动就滚动到底部
        // 使用较长延迟确保 DOM 已更新
        if (shouldFollowScrollRef.current) {
          setTimeout(() => {
            scrollToBottom()
          }, 30)
        }
      }

      // 准备查询参数
      const state = useSettingsStore.getState()  // 获取设置 Store 当前状态

      // 如果用户提示词存在且非空，添加到历史记录
      if (state.querySettings.user_prompt && state.querySettings.user_prompt.trim()) {
        state.addUserPromptToHistory(state.querySettings.user_prompt.trim())
      }

      // 确定生效的查询模式（前缀覆盖优先，否则用设置中的模式）
      const effectiveMode = modeOverride || state.querySettings.mode

      // 确定生效的历史轮数（bypass 模式下有覆盖逻辑）
      const configuredHistoryTurns = state.querySettings.history_turns || 0
      // bypass 模式且未配置历史轮数时，默认用 3 轮
      const effectiveHistoryTurns = (effectiveMode === 'bypass' && configuredHistoryTurns === 0)
        ? 3
        : configuredHistoryTurns

      // 组装查询参数对象
      const queryParams = {
        ...state.querySettings,        // 展开所有查询设置
        query: actualQuery,            // 实际查询文本
        response_type: 'Multiple Paragraphs',  // 响应类型：多段落
        // 对话历史：如果启用了历史轮数，取最近 N 轮（每轮 2 条消息）
        conversation_history: effectiveHistoryTurns > 0
          ? prevMessages
            .filter((m) => m.isError !== true)  // 过滤掉错误消息
            .slice(-effectiveHistoryTurns * 2)  // 取最近 N*2 条
            .map((m) => ({ role: m.role, content: m.content }))  // 只保留角色和内容
          : [],
        ...(modeOverride ? { mode: modeOverride } : {})  // 有模式覆盖时加上 mode 字段
      }

      try {
        // 执行查询
        if (state.querySettings.stream) {
          // 流式查询：逐块接收响应
          let errorMessage = ''
          // queryTextStream 会反复调用 updateAssistantMessage 追加分块内容
          await queryTextStream(queryParams, updateAssistantMessage, (error) => {
            errorMessage += error  // 收集错误信息
          }, controller.signal)  // 传入中止信号
          if (errorMessage) {
            // 有错误时，把已有内容和错误拼接后显示
            if (assistantMessage.content) {
              errorMessage = assistantMessage.content + '\n' + errorMessage
            }
            updateAssistantMessage(errorMessage, true)  // 标记为错误消息
          }
        } else {
          // 非流式查询：一次性接收完整响应
          const response = await queryText(queryParams, controller.signal)
          updateAssistantMessage(response.response)  // 显示完整响应
        }
      } catch (err) {
        // 如果用户终止了查询，handleStop 已经处理了消息状态；
        // 不要把它渲染成错误。
        if (!controller.signal.aborted) {
          updateAssistantMessage(`${t('retrievePanel.retrieval.error')}\n${errorMessage(err)}`, true)
        }
      } finally {
        // 只有拥有控制权且未被终止的查询才执行全局清理。被终止的
        // 查询的控制器已被 handleStop 置空（它也持久化了终止的历史），
        // 被取代的查询不再拥有 ref——两者都在这里跳过，这样我们就不会
        // 重置共享的思考 ref / isLoading / 历史，避免破坏刚启动的查询
        // （会打断其 COT 动画）或撤销停止后的清除。
        if (abortControllerRef.current === controller) {
          // 清除加载状态并把消息添加到状态
          setIsLoading(false)
          isReceivingResponseRef.current = false
          abortControllerRef.current = null

          // 带错误处理的增强清理，防止内存泄漏
          try {
            // 最终 COT 状态验证和清理
            const finalCotResult = parseCOTContent(assistantMessage.content)

            // 强制设置最终状态——流已结束所以思考必为 false
            assistantMessage.isThinking = false

            // 如果有完整思考块但未计算时间，做最终计算
            if (finalCotResult.hasValidThinkBlock && thinkingStartTime.current && !assistantMessage.thinkingTime) {
              const duration = (Date.now() - thinkingStartTime.current) / 1000
              assistantMessage.thinkingTime = parseFloat(duration.toFixed(2))
            }

            // 确保显示内容根据最终解析结果正确设置
            if (finalCotResult.displayContent !== undefined) {
              assistantMessage.displayContent = finalCotResult.displayContent
            }

          } catch (error) {
            console.error('Error in final COT state validation:', error)
            // 出错时强制重置状态
            assistantMessage.isThinking = false
          } finally {
            // 无论是否出错都确保清理发生
            thinkingStartTime.current = null
          }

          // 带错误处理地保存历史记录
          try {
            useSettingsStore
              .getState()
              .setRetrievalHistory([...prevMessages, userMessage, assistantMessage])
          } catch (error) {
            console.error('Error saving retrieval history:', error)
          }
        }
      }
    },
    [inputValue, isLoading, messages, setMessages, t, scrollToBottom]  // 依赖项
  )

  // 键盘按键处理函数
  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && e.shiftKey) {
      // Shift+Enter：插入换行符（不提交）
      e.preventDefault()
      const target = e.target as HTMLInputElement | HTMLTextAreaElement
      const start = target.selectionStart || 0  // 光标起始位置
      const end = target.selectionEnd || 0      // 光标结束位置
      // 在光标处插入换行符
      const newValue = inputValue.slice(0, start) + '\n' + inputValue.slice(end)
      setInputValue(newValue)

      // 把光标设置到换行符之后，并在需要时调整高度
      setTimeout(() => {
        if (target.setSelectionRange) {
          target.setSelectionRange(start + 1, start + 1)
        }

        // 组件切换后手动触发文本域高度调整
        if (inputRef.current && inputRef.current.tagName === 'TEXTAREA') {
          adjustTextareaHeight(inputRef.current as HTMLTextAreaElement)
        }
      }, 0)
    } else if (e.key === 'Enter' && !e.shiftKey) {
      // Enter（不按 Shift）：提交表单
      e.preventDefault()
      handleSubmit(e as any)
    }
  }, [inputValue, handleSubmit, adjustTextareaHeight])

  // 粘贴事件处理函数
  const handlePaste = useCallback((e: React.ClipboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    // 获取粘贴的文本内容
    const pastedText = e.clipboardData.getData('text')

    // 检查是否包含换行符
    if (pastedText.includes('\n')) {
      e.preventDefault() // 阻止默认粘贴行为

      // 获取当前光标位置
      const target = e.target as HTMLInputElement | HTMLTextAreaElement
      const start = target.selectionStart || 0
      const end = target.selectionEnd || 0

      // 构建新值（在光标处插入粘贴内容）
      const newValue = inputValue.slice(0, start) + pastedText + inputValue.slice(end)

      // Update state (this will trigger component switch to Textarea)
      setInputValue(newValue)

      // Set cursor position to end of pasted content
      setTimeout(() => {
        if (inputRef.current && inputRef.current.setSelectionRange) {
          const newCursorPosition = start + pastedText.length
          inputRef.current.setSelectionRange(newCursorPosition, newCursorPosition)
        }
      }, 0)
    }
    // If no newlines, let default paste behavior continue
  }, [inputValue])

  // Effect to handle component switching and maintain focus
  useEffect(() => {
    if (inputRef.current) {
      // When component type changes, restore focus and cursor position
      const currentElement = inputRef.current
      const cursorPosition = currentElement.selectionStart || inputValue.length

      // Use requestAnimationFrame to ensure DOM update is complete
      requestAnimationFrame(() => {
        currentElement.focus()
        if (currentElement.setSelectionRange) {
          currentElement.setSelectionRange(cursorPosition, cursorPosition)
        }
      })
    }
  }, [hasMultipleLines, inputValue.length]) // Include inputValue.length dependency

  // Effect to adjust textarea height when switching to multi-line mode
  useEffect(() => {
    if (hasMultipleLines && inputRef.current && inputRef.current.tagName === 'TEXTAREA') {
      adjustTextareaHeight(inputRef.current as HTMLTextAreaElement)
    }
  }, [hasMultipleLines, inputValue, adjustTextareaHeight])

  // 跟踪流式输出期间是否应该跟随滚动的引用（用 ref 实现同步更新）
  const shouldFollowScrollRef = useRef(true)
  const thinkingStartTime = useRef<number | null>(null)  // 思考开始时间戳
  const thinkingProcessed = useRef(false)                // 思考是否已处理
  // 进行中查询（流式或非流式）的中止控制器
  const abortControllerRef = useRef<AbortController | null>(null)
  // 当前正在接收响应的助手消息 ID
  const activeAssistantIdRef = useRef<string | null>(null)
  // 跟踪用户交互是否来自表单区域的引用
  const isFormInteractionRef = useRef(false)
  // 跟踪滚动是否由程序触发的引用
  const programmaticScrollRef = useRef(false)
  // 跟踪当前是否正在接收流式响应的引用
  const isReceivingResponseRef = useRef(false)
  const messagesEndRef = useRef<HTMLDivElement>(null)        // 消息列表末尾的引用（用于滚动）
  const messagesContainerRef = useRef<HTMLDivElement>(null)  // 消息容器的引用

  // 添加清理 effect 防止内存泄漏
  useEffect(() => {
    // 组件清理——重置定时器状态防止内存泄漏
    return () => {
      if (thinkingStartTime.current) {
        thinkingStartTime.current = null;
      }
      if (stopCooldownTimerRef.current) {
        clearTimeout(stopCooldownTimerRef.current);
        stopCooldownTimerRef.current = null;
      }
    };
  }, []);

  // 添加事件监听器，检测用户何时手动与容器交互
  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container) return;

    // 处理明显的鼠标滚轮事件——只在用户刻意滚动时禁用自动滚动
    const handleWheel = (e: WheelEvent) => {
      // 只考虑明显的滚轮移动（超过 10px）
      if (Math.abs(e.deltaY) > 10 && !isFormInteractionRef.current) {
        shouldFollowScrollRef.current = false;  // 用户手动滚动，停止自动跟随
      }
    };

    // 处理滚动事件——只在非程序触发且是明显滚动时禁用自动滚动
    const handleScroll = throttle(() => {
      // 如果是程序触发的滚动，不禁用自动滚动
      if (programmaticScrollRef.current) {
        programmaticScrollRef.current = false;
        return;
      }

      // 检查是否滚动到底部或非常接近底部
      const container = messagesContainerRef.current;
      if (container) {
        // 计算距离底部还有多少像素
        const isAtBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 20;

        // 在底部则启用自动滚动，否则禁用
        if (isAtBottom) {
          shouldFollowScrollRef.current = true;
        } else if (!isFormInteractionRef.current && !isReceivingResponseRef.current) {
          shouldFollowScrollRef.current = false;
        }
      }
    }, 30);  // 节流：30ms 内最多执行一次

    // 添加事件监听器——只监听滚轮和滚动事件
    container.addEventListener('wheel', handleWheel as EventListener);
    container.addEventListener('scroll', handleScroll as EventListener);

    // 清理：移除事件监听器
    return () => {
      container.removeEventListener('wheel', handleWheel as EventListener);
      container.removeEventListener('scroll', handleScroll as EventListener);
    };
  }, []);

  // 给表单区域添加事件监听器，防止与表单交互时禁用自动滚动
  useEffect(() => {
    const form = document.querySelector('form');  // 查找表单元素
    if (!form) return;

    const handleFormMouseDown = () => {
      // 设置标志表示表单交互
      isFormInteractionRef.current = true;

      // 短暂延迟后重置标志
      setTimeout(() => {
        isFormInteractionRef.current = false;
      }, 500); // 给表单交互足够时间完成
    };

    form.addEventListener('mousedown', handleFormMouseDown);

    return () => {
      form.removeEventListener('mousedown', handleFormMouseDown);
    };
  }, []);

  // 使用较长的防抖时间，在大量消息更新时提升性能
  // 【什么是防抖（debounce）？】
  // 防抖指事件频繁触发时，只在停止触发后延迟一段时间才执行一次。
  // 这里消息频繁更新时，每 150ms 才处理一次滚动。
  const debouncedMessages = useDebounce(messages, 150)
  useEffect(() => {
    // 只在启用自动滚动时才滚动
    if (shouldFollowScrollRef.current) {
      // 消息变化时强制滚动到底部
      scrollToBottom()
    }
  }, [debouncedMessages, scrollToBottom])


  // 清空所有消息（点击"清除"按钮时调用）
  const clearMessages = useCallback(() => {
    setMessages([])  // 清空消息列表
    useSettingsStore.getState().setRetrievalHistory([])  // 同时清空历史记录
  }, [setMessages])

  // 停止进行中的查询。立即释放 UI，让用户无需等待被中止的请求
  // 结束就能开始新查询。把活动的助手消息标记为已终止并停止其 COT 转圈动画。
  const handleStop = useCallback(() => {
    const controller = abortControllerRef.current
    if (!controller) return  // 没有进行中的查询则不处理
    controller.abort()  // 中止网络请求
    // 放弃所有权，让被中止查询的延迟 `finally` 跳过其清理。
    // 否则它仍会认为自己是活动查询，把过时的对话写回历史——
    // 撤销用户在停止后执行的清除（被清的聊天会在重载后重现）。
    // eslint-disable-next-line react-hooks/immutability
    abortControllerRef.current = null

    // 终结被终止的助手消息（停止其 COT 转圈动画，标记为已中止）
    // 并立即持久化，使终止状态成为权威保存的历史。
    const activeId = activeAssistantIdRef.current
    const finalizedMessages = messages.map((m) => {
      if (m.id !== activeId) return m  // 不是活动消息则原样返回
      // 思考中途被终止：终结 COT 块，使部分推理保持可见
      // （作为"思考时间 Xs"块，保持用户留下的展开状态），
      // 而不是在 isThinking 被清除后消失。
      let thinkingTime = m.thinkingTime ?? null
      if (m.isThinking && thinkingTime === null && thinkingStartTime.current) {
        // 计算思考耗时
        thinkingTime = parseFloat(((Date.now() - thinkingStartTime.current) / 1000).toFixed(2))
      }
      return { ...m, isThinking: false, isAborted: true, thinkingTime }
    })
    setMessages(finalizedMessages)  // 更新消息列表
    try {
      // 保存终止后的历史
      useSettingsStore.getState().setRetrievalHistory(finalizedMessages)
    } catch (error) {
      console.error('Error saving retrieval history:', error)
    }

    // 被跳过的 `finally` 不会重置这些共享的思考 ref。
    // eslint-disable-next-line react-hooks/immutability
    thinkingStartTime.current = null
    // eslint-disable-next-line react-hooks/immutability
    thinkingProcessed.current = false

    setIsLoading(false)  // 清除加载状态
    // 取消任何挂起的停止按钮冷却，为下次查询重置。
    if (stopCooldownTimerRef.current) {
      clearTimeout(stopCooldownTimerRef.current)
      stopCooldownTimerRef.current = null
    }
    setStopDisabled(false)
    // eslint-disable-next-line react-hooks/immutability
    isReceivingResponseRef.current = false
  }, [messages, setMessages])

  // 用户点击消息容器内部时禁用自动滚动。
  // ref 变更模式是故意的，与别处的变更方式一致
  // （上面 effect 中的滚轮/滚动处理器）；linter 仍会在这里标记。
  const handleMessagesContainerClick = useCallback(() => {
    if (shouldFollowScrollRef.current) {
      // eslint-disable-next-line react-hooks/immutability
      shouldFollowScrollRef.current = false;  // 点击后停止自动滚动
    }
  }, [])

  // 处理复制消息内容，带健壮的剪贴板支持
  const handleCopyMessage = useCallback(async (message: MessageWithError) => {
    // 确定要复制的内容：用户消息复制 content，助手消息优先复制 displayContent
    const contentToCopy = message.role === 'user'
      ? (message.content || '')
      : (message.displayContent !== undefined ? message.displayContent : (message.content || ''));

    // 内容为空时提示错误
    if (!contentToCopy.trim()) {
      toast.error(t('retrievePanel.chatMessage.copyEmpty', 'No content to copy'));
      return;
    }

    try {
      // 调用剪贴板工具函数执行复制
      const result = await copyToClipboard(contentToCopy);

      if (result.success) {
        // 显示成功消息（包含使用的复制方法）
        const methodMessages: Record<string, string> = {
          'clipboard-api': t('retrievePanel.chatMessage.copySuccess', 'Content copied to clipboard'),
          'execCommand': t('retrievePanel.chatMessage.copySuccessLegacy', 'Content copied (legacy method)'),
          'manual-select': t('retrievePanel.chatMessage.copySuccessManual', 'Content copied (manual method)'),
          'fallback': t('retrievePanel.chatMessage.copySuccess', 'Content copied to clipboard')
        };

        toast.success(methodMessages[result.method] || t('retrievePanel.chatMessage.copySuccess', 'Content copied to clipboard'));
      } else {
        // 显示错误及退化方案说明
        if (result.method === 'fallback') {
          toast.error(
            result.error || t('retrievePanel.chatMessage.copyFailed', 'Failed to copy content'),
            {
              description: t('retrievePanel.chatMessage.copyManualInstruction', 'Please select and copy the text manually')
            }
          );
        } else {
          toast.error(
            t('retrievePanel.chatMessage.copyFailed', 'Failed to copy content'),
            {
              description: result.error
            }
          );
        }
      }
    } catch (err) {
      console.error('Clipboard operation failed:', err);
      toast.error(
        t('retrievePanel.chatMessage.copyError', 'Copy operation failed'),
        {
          description: err instanceof Error ? err.message : 'Unknown error occurred'
        }
      );
    }
  }, [t])

  // ==================== JSX 渲染部分 ====================
  // 返回检索界面的完整结构：左侧是聊天区 + 输入框，右侧是查询设置面板
  return (
    // 最外层容器：弹性布局、占满全屏、底部留白
    <div className="flex size-full gap-2 px-2 pb-12 overflow-hidden">
      {/* 左侧主区域：聊天消息 + 输入表单 */}
      <div className="flex grow flex-col gap-4">
        {/* 消息显示区域（可滚动） */}
        <div className="relative grow">
          <div
            ref={messagesContainerRef}  // 绑定容器引用（用于滚动控制）
            className="bg-primary-foreground/60 absolute inset-0 flex flex-col overflow-auto rounded-lg border p-2"
            onClick={handleMessagesContainerClick}  // 点击时禁用自动滚动
          >
            <div className="flex min-h-0 flex-1 flex-col gap-2">
              {/* 条件渲染：没有消息时显示提示文字 */}
              {messages.length === 0 ? (
                <div className="text-muted-foreground flex h-full items-center justify-center text-lg">
                  {t('retrievePanel.retrieval.startPrompt')}
                </div>
              ) : (
                // 有消息时：遍历所有消息并渲染
                messages.map((message) => {
                  return (
                    <div
                      key={message.id} // 用稳定 ID 作为 key（React 列表渲染要求）
                      // 用户消息靠右，助手消息靠左
                      className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'} items-end gap-2`}
                    >
                      {/* 用户消息左侧的复制按钮 */}
                      {message.role === 'user' && (
                        <Button
                          onClick={() => handleCopyMessage(message)}
                          className="mb-2 size-6 rounded-md opacity-60 transition-opacity hover:opacity-100 shrink-0"
                          tooltip={t('retrievePanel.chatMessage.copyTooltip')}
                          variant="ghost"
                          size="icon"
                        >
                          <CopyIcon className="size-4" />
                        </Button>
                      )}
                      {/* 聊天消息组件（渲染单条消息内容） */}
                      <ChatMessage message={message} isTabActive={isRetrievalTabActive} />
                      {/* 助手消息右侧的复制按钮 */}
                      {message.role === 'assistant' && (
                        <Button
                          onClick={() => handleCopyMessage(message)}
                          className="mb-2 size-6 rounded-md opacity-60 transition-opacity hover:opacity-100 shrink-0"
                          tooltip={t('retrievePanel.chatMessage.copyTooltip')}
                          variant="ghost"
                          size="icon"
                        >
                          <CopyIcon className="size-4" />
                        </Button>
                      )}
                    </div>
                  );
                })
              )}
              {/* 消息列表末尾的空 div（滚动目标点） */}
              <div ref={messagesEndRef} className="pb-1" />
            </div>
          </div>
        </div>

        {/* 输入表单：清除按钮 + 输入框 + 发送/停止按钮 */}
        <form
          onSubmit={handleSubmit}  // 表单提交时触发查询
          className="flex shrink-0 items-center gap-2"
          autoComplete="on"
          method="post"
          action="#"
          role="search"
        >
          {/* 隐藏的提交按钮，确保表单符合 HTML 标准 */}
          <input type="submit" style={{ display: 'none' }} tabIndex={-1} />
          {/* 清除按钮：清空所有消息 */}
          <Button
            type="button"
            variant="outline"
            onClick={clearMessages}
            disabled={isLoading}  // 加载中禁用
            size="sm"
          >
            <EraserIcon />
            {t('retrievePanel.retrieval.clear')}
          </Button>
          {/* 输入框容器 */}
          <div className="flex-1 relative">
            {/* 无障碍标签（屏幕阅读器用，视觉隐藏） */}
            <label htmlFor="query-input" className="sr-only">
              {t('retrievePanel.retrieval.placeholder')}
            </label>
            {/* 智能切换：多行用 Textarea，单行用 Input */}
            {hasMultipleLines ? (
              // 多行文本域
              <Textarea
                ref={inputRef as React.RefObject<HTMLTextAreaElement>}
                id="query-input"
                autoComplete="on"
                className="w-full min-h-[40px] max-h-[120px] overflow-y-auto"
                value={inputValue}
                onChange={handleChange}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                placeholder={t('retrievePanel.retrieval.placeholder')}
                disabled={isLoading}
                rows={1}
                style={{
                  resize: 'none',
                  height: 'auto',
                  minHeight: '40px',
                  maxHeight: '120px'
                }}
                // 输入时自动调整高度
                onInput={(e: React.FormEvent<HTMLTextAreaElement>) => {
                  const target = e.target as HTMLTextAreaElement
                  requestAnimationFrame(() => {
                    target.style.height = 'auto'
                    target.style.height = Math.min(target.scrollHeight, 120) + 'px'
                  })
                }}
              />
            ) : (
              // 单行输入框
              <Input
                ref={inputRef as React.RefObject<HTMLInputElement>}
                id="query-input"
                autoComplete="on"
                className="w-full"
                value={inputValue}
                onChange={handleChange}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                placeholder={t('retrievePanel.retrieval.placeholder')}
                disabled={isLoading}
              />
            )}
            {/* 输入框下方的错误消息 */}
            {inputError && (
              <div className="absolute left-0 top-full mt-1 text-xs text-red-500">{inputError}</div>
            )}
          </div>
          {/* 加载中显示停止按钮，否则显示发送按钮 */}
          {isLoading ? (
            <Button type="button" variant="destructive" onClick={handleStop} disabled={stopDisabled} size="sm">
              <SquareIcon />
              {t('retrievePanel.retrieval.stop')}
            </Button>
          ) : (
            <Button type="submit" variant="default" size="sm">
              <SendIcon />
              {t('retrievePanel.retrieval.send')}
            </Button>
          )}
        </form>
      </div>
      {/* 右侧查询设置面板（模式、top_k 等参数） */}
      <QuerySettings />
    </div>
  )
}
