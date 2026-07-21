/**
 * DocumentManager.tsx - 文档管理器组件
 *
 * 【文件作用】
 * 这是"文档"标签页的核心组件，负责管理所有上传的文档：
 * - 显示文档列表（带分页、排序、筛选）
 * - 上传新文档、删除文档、清空所有文档
 * - 显示每个文档的处理状态（待处理/解析中/分析中/完成/失败）
 * - 扫描新文档、查看管道状态
 *
 * 【文档处理流程】
 * 上传 → PENDING(待处理) → PARSING(解析中) → ANALYZING(分析中)
 *      → PROCESSING(处理中) → PROCESSED(完成) 或 FAILED(失败)
 */

// ==================== 导入 React Hook 和工具 ====================
import { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { useTranslation } from 'react-i18next'  // 国际化翻译
import { useSettingsStore } from '@/stores/settings'  // 设置 Store
import Button from '@/components/ui/Button'  // 按钮组件
import { cn } from '@/lib/utils'  // 类名合并工具
// 表格组件（用于显示文档列表）
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow
} from '@/components/ui/Table'
// 卡片组件
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/Card'
import EmptyCard from '@/components/ui/EmptyCard'  // 空状态卡片
import Checkbox from '@/components/ui/Checkbox'      // 复选框（多选文档）
// 文档操作对话框组件
import UploadDocumentsDialog from '@/components/documents/UploadDocumentsDialog'  // 上传对话框
import ClearDocumentsDialog from '@/components/documents/ClearDocumentsDialog'    // 清空对话框
import DeleteDocumentsDialog from '@/components/documents/DeleteDocumentsDialog'  // 删除对话框
import PaginationControls from '@/components/ui/PaginationControls'  // 分页控制
// 对话框组件
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger
} from '@/components/ui/Dialog'
// 工具提示组件
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'

// ==================== 导入文档 API 和类型 ====================
import {
  scanNewDocuments,                  // 扫描新文档 API
  getDocumentsPaginatedWithTimeout,  // 分页获取文档 API
  DocsStatusesResponse,              // 文档状态响应类型
  DocStatus,                         // 文档状态枚举
  DocStatusResponse,                 // 单个文档状态响应
  DocumentsRequest,                  // 文档请求类型
  PaginationInfo                     // 分页信息类型
} from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'  // 错误消息提取
import { toast } from 'sonner'              // 轻提示通知
import { useBackendState } from '@/stores/state'  // 后端状态 Store
import { copyToClipboard } from '@/utils/clipboard'  // 复制到剪贴板

// 导入图标组件
import { RefreshCwIcon, ActivityIcon, ArrowUpIcon, ArrowDownIcon, RotateCcwIcon, CheckSquareIcon, XIcon, AlertTriangle, Info, CopyIcon } from 'lucide-react'
import PipelineStatusDialog from '@/components/documents/PipelineStatusDialog'  // 管道状态对话框
// 文档状态筛选工具
import {
  getStatusBucket,        // 获取状态所属桶
  getStatusRequestFilters,  // 获取状态请求筛选器
  matchesStatusFilter,    // 判断是否匹配状态筛选
  type StatusBucket,      // 状态桶类型
  type StatusFilter       // 状态筛选类型
} from '@/features/documentStatusFilters'

// 状态显示配置类型（标签键 + 样式类名）
type StatusDisplayConfig = {
  labelKey: string   // 国际化标签键
  className: string  // CSS 样式类名
}

// 状态桶数组：完成/解析/分析/处理/失败
const STATUS_BUCKETS: StatusBucket[] = ['completed', 'parse', 'analyze', 'process', 'failed']

// 在组件外部定义工具函数，提升性能并避免依赖问题
// 从计数对象中获取指定键的数值（尝试多个键名）
const getCountValue = (counts: Record<string, number>, ...keys: string[]): number => {
  for (const key of keys) {
    const value = counts[key]
    if (typeof value === 'number') {
      return value  // 找到数值就返回
    }
  }
  return 0  // 都没找到返回 0
}

// 获取多个键的计数总和
const getAggregateCount = (counts: Record<string, number>, ...keys: string[]): number =>
  keys.reduce((total, key) => total + getCountValue(counts, key), 0)

// 判断是否有正在处理中的文档
const hasActiveDocumentsStatus = (counts: Record<string, number>): boolean =>
  getAggregateCount(counts, 'PROCESSING', 'processing', 'PARSING', 'parsing', 'ANALYZING', 'analyzing') > 0 ||
  getCountValue(counts, 'PENDING', 'pending') > 0 ||
  getCountValue(counts, 'PREPROCESSED', 'preprocessed') > 0

// 把文档列表按状态桶分组（兼容旧版格式）
const buildLegacyDocs = (documents: DocStatusResponse[]): DocsStatusesResponse => {
  // 初始化每个状态桶为空数组
  const statuses = STATUS_BUCKETS.reduce<Record<StatusBucket, DocStatusResponse[]>>((acc, status) => {
    acc[status] = []
    return acc
  }, {} as Record<StatusBucket, DocStatusResponse[]>)

  // 遍历文档，按状态放入对应的桶
  documents.forEach((doc) => {
    const bucket = getStatusBucket(doc.status)
    if (bucket) statuses[bucket].push(doc)
  })

  return { statuses }
}

// 获取用于显示的文件名（太长则截断）
const getDisplayFileName = (doc: DocStatusResponse, maxLength: number = 20): string => {
  // 检查 file_path 是否存在且为非空字符串
  if (!doc.file_path || typeof doc.file_path !== 'string' || doc.file_path.trim() === '') {
    return doc.id;  // 没有文件路径时用文档 ID
  }

  // 尝试从路径中提取文件名（取最后一段）
  const parts = doc.file_path.split('/');
  const fileName = parts[parts.length - 1];

  // 确保提取的文件名有效
  if (!fileName || fileName.trim() === '') {
    return doc.id;
  }

  // 文件名超过 maxLength 则截断并加省略号
  return fileName.length > maxLength
    ? fileName.slice(0, maxLength) + '...'
    : fileName;
};

// 格式化元数据（把时间戳转为可读日期）
const formatMetadata = (metadata: Record<string, any>): string => {
  const formattedMetadata = { ...metadata };  // 复制一份避免修改原对象

  // 格式化解析开始时间（Unix 时间戳 → 本地日期字符串）
  if (formattedMetadata.parse_start_time && typeof formattedMetadata.parse_start_time === 'number') {
    const date = new Date(formattedMetadata.parse_start_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.parse_start_time = date.toLocaleString();
    }
  }

  // 格式化解析结束时间
  if (formattedMetadata.parse_end_time && typeof formattedMetadata.parse_end_time === 'number') {
    const date = new Date(formattedMetadata.parse_end_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.parse_end_time = date.toLocaleString();
    }
  }

  if (formattedMetadata.analyzing_start_time && typeof formattedMetadata.analyzing_start_time === 'number') {
    const date = new Date(formattedMetadata.analyzing_start_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.analyzing_start_time = date.toLocaleString();
    }
  }

  if (formattedMetadata.analyzing_end_time && typeof formattedMetadata.analyzing_end_time === 'number') {
    const date = new Date(formattedMetadata.analyzing_end_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.analyzing_end_time = date.toLocaleString();
    }
  }

  if (formattedMetadata.process_start_time && typeof formattedMetadata.process_start_time === 'number') {
    const date = new Date(formattedMetadata.process_start_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.process_start_time = date.toLocaleString();
    }
  }

  if (formattedMetadata.process_end_time && typeof formattedMetadata.process_end_time === 'number') {
    const date = new Date(formattedMetadata.process_end_time * 1000);
    if (!isNaN(date.getTime())) {
      formattedMetadata.process_end_time = date.toLocaleString();
    }
  }

  const formatValue = (value: any, indent = 0): string => {
    if (value === null) return 'null';
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      return String(value);
    }

    if (Array.isArray(value)) {
      if (value.length === 0) return '[]';
      return `[${value
        .map(item => {
          if (item === null) return 'null';
          if (typeof item === 'object') return JSON.stringify(item);
          return String(item);
        })
        .join(', ')}]`;
    }

    if (typeof value === 'object') {
      const entries = Object.entries(value).sort(([a], [b]) => a.localeCompare(b));
      if (entries.length === 0) return '{}';
      return entries
        .map(([key, child]) => {
          const renderedChild = formatValue(child, indent + 1);
          const prefix = '  '.repeat(indent);
          if (typeof child === 'object' && child !== null && !Array.isArray(child)) {
            return `${prefix}${key}:\n${renderedChild}`;
          }
          return `${prefix}${key}: ${renderedChild}`;
        })
        .join('\n');
    }

    return String(value);
  };

  return Object.entries(formattedMetadata)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, value]) => {
      const rendered = formatValue(value, 1);
      if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
        return `${key}:\n${rendered}`;
      }
      return `${key}: ${rendered}`;
    })
    .join('\n');
};

// 判断文档是否有详细信息（跟踪 ID、错误消息或元数据）
const hasDocumentDetails = (doc: DocStatusResponse): boolean => {
  return Boolean(
    doc.track_id ||  // 有跟踪 ID
    doc.error_msg ||  // 有错误消息
    (doc.metadata && Object.keys(doc.metadata).length > 0)  // 有非空元数据
  )
}

// 格式化文档详细信息为可读字符串
const formatDocumentDetails = (doc: DocStatusResponse): string => {
  const details: string[] = []  // 收集各部分详情

  // 添加跟踪 ID
  if (doc.track_id) {
    details.push(`Track ID: ${doc.track_id}`)
  }

  // 添加格式化后的元数据
  if (doc.metadata && Object.keys(doc.metadata).length > 0) {
    details.push(formatMetadata(doc.metadata))
  }

  // 添加错误消息
  if (doc.error_msg) {
    details.push(`Error Message:\n${doc.error_msg}`)
  }

  return details.join('\n\n')  // 用空行分隔各部分
}

// 文档状态详情对话框组件（点击信息图标弹出）
const DocumentStatusDetailsDialog = ({ doc }: { doc: DocStatusResponse }) => {
  const { t } = useTranslation()  // 翻译函数
  const details = formatDocumentDetails(doc)  // 格式化详情文本

  const openLabel = t('documentPanel.documentManager.details.openTooltip')  // 打开提示
  const copyLabel = t('documentPanel.documentManager.details.copyTooltip')  // 复制提示

  // 复制详情到剪贴板
  const handleCopy = async () => {
    const result = await copyToClipboard(details)

    if (result.success) {
      toast.success(t('documentPanel.documentManager.details.copySuccess'))
    } else {
      toast.error(t('documentPanel.documentManager.details.copyFailed'))
    }
  }

  return (
    <Dialog>
      {/* 触发按钮：有错误显示黄色警告图标，否则显示蓝色信息图标 */}
      <DialogTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="ml-2 size-7"
          tooltip={openLabel}
          side="top"
          aria-label={openLabel}
        >
          {doc.error_msg ? (
            <AlertTriangle className="h-4 w-4 text-yellow-500" />
          ) : (
            <Info className="h-4 w-4 text-blue-500" />
          )}
        </Button>
      </DialogTrigger>
      {/* 对话框内容 */}
      <DialogContent
        className="max-w-2xl"
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          ;(e.currentTarget as HTMLElement | null)?.focus()
        }}
        onCloseAutoFocus={(e) => e.preventDefault()}
      >
        {/* 对话框头部：标题 + 文档 ID */}
        <DialogHeader>
          <DialogTitle>{t('documentPanel.documentManager.details.title')}</DialogTitle>
          <DialogDescription className="break-all">
            {doc.id}
          </DialogDescription>
        </DialogHeader>

        {/* 详情内容区域（带复制按钮） */}
        <div className="relative rounded-md border bg-muted/30">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="absolute top-2 right-2 z-10 size-7 bg-background/80 hover:bg-accent"
            onClick={handleCopy}
            tooltip={copyLabel}
            side="left"
            aria-label={copyLabel}
          >
            <CopyIcon className="h-4 w-4" />
          </Button>
          <div className="max-h-[60vh] overflow-y-auto p-3 pr-12">
            <pre className="whitespace-pre-wrap break-words text-sm">{details}</pre>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}

// 管道忙碌时的脉冲动画样式（CSS 关键帧动画）
// 【什么是 CSS 动画？】通过 @keyframes 定义动画各阶段的样式，浏览器自动补间过渡
// 这里让管道状态按钮在忙碌时呈现红色闪烁效果，提醒用户后台正在处理文档
const pulseStyle = `
@keyframes pulse {
  0% {
    background-color: rgb(255 0 0 / 0.1);
    border-color: rgb(255 0 0 / 0.2);
  }
  50% {
    background-color: rgb(255 0 0 / 0.2);
    border-color: rgb(255 0 0 / 0.4);
  }
  100% {
    background-color: rgb(255 0 0 / 0.1);
    border-color: rgb(255 0 0 / 0.2);
  }
}

.dark .pipeline-busy {
  animation: dark-pulse 2s infinite;
}

@keyframes dark-pulse {
  0% {
    background-color: rgb(255 0 0 / 0.2);
    border-color: rgb(255 0 0 / 0.4);
  }
  50% {
    background-color: rgb(255 0 0 / 0.3);
    border-color: rgb(255 0 0 / 0.6);
  }
  100% {
    background-color: rgb(255 0 0 / 0.2);
    border-color: rgb(255 0 0 / 0.4);
  }
}

.pipeline-busy {
  animation: pulse 2s infinite;
  border: 1px solid;
}
`;

// ==================== 排序和查询相关类型定义 ====================
// 排序字段：可以按创建时间、更新时间、文档 ID、文件路径排序
type SortField = 'created_at' | 'updated_at' | 'id' | 'file_path';
// 排序方向：升序(asc=从小到大) 或 降序(desc=从大到小)
type SortDirection = 'asc' | 'desc';
// 查询快照：记录当前查询的所有参数（用于刷新时重建请求）
type QuerySnapshot = {
  statusFilter: StatusFilter   // 状态筛选条件
  page: number                 // 当前页码
  pageSize: number             // 每页显示数量
  sortField: SortField         // 排序字段
  sortDirection: SortDirection // 排序方向
}
// 刷新请求类型：区分"智能刷新"（自动轮询）和"手动刷新"（用户点击）
// 【什么是联合类型？】用 | 连接多个类型，表示值可以是其中任意一种
type RefreshRequest =
  | {
    type: 'intelligent';
    query: QuerySnapshot;
    customTimeout?: number;
    requestVersion: number;
  }
  | {
    type: 'manual';
    query: QuerySnapshot;
    requestVersion: number;
  };

// ==================== 文档管理器主组件 ====================
// 这是整个"文档"标签页的核心组件，管理文档列表的显示、刷新、筛选、排序等
export default function DocumentManager() {
  // 跟踪组件是否仍然挂载（防止组件卸载后还更新状态导致报错）
  // 【什么是 useRef？】创建一个"可变容器"，其值在组件重新渲染时不会丢失
  const isMountedRef = useRef(true);

  // 设置挂载/卸载状态跟踪。
  // 待处理的节流/探测定时器不会在卸载时显式清除——
  // 每个定时器回调都会先检查 isMountedRef，所以即使意外触发也不会执行任何操作
  useEffect(() => {
    isMountedRef.current = true;  // 组件挂载时标记为"已挂载"

    // 处理页面刷新/关闭事件
    const handleBeforeUnload = () => {
      isMountedRef.current = false;  // 页面即将卸载时标记为"未挂载"
    };

    // 监听浏览器关闭/刷新事件
    window.addEventListener('beforeunload', handleBeforeUnload);

    // 清理函数：组件卸载时执行（移除事件监听、标记为未挂载）
    return () => {
      isMountedRef.current = false;
      window.removeEventListener('beforeunload', handleBeforeUnload);
    };
  }, []);  // 空依赖数组 = 只在组件挂载和卸载时执行一次

  // 是否显示管道状态对话框
  const [showPipelineStatus, setShowPipelineStatus] = useState(false)
  const { t, i18n } = useTranslation()  // t=翻译函数，i18n=国际化实例（获取文字方向等）
  const health = useBackendState.use.health()  // 后端是否健康（能否连接）
  const pipelineActive = useBackendState.use.pipelineActive()  // 管道是否正在处理文档

  // 旧版状态（向后兼容）：存储按状态分组的文档
  const [docs, setDocs] = useState<DocsStatusesResponse | null>(null)

  // 从设置 Store 获取各种用户偏好设置
  const currentTab = useSettingsStore.use.currentTab()  // 当前激活的标签页
  const showFileName = useSettingsStore.use.showFileName()  // 是否显示文件名（而非 ID）
  const setShowFileName = useSettingsStore.use.setShowFileName()  // 设置是否显示文件名
  const documentsPageSize = useSettingsStore.use.documentsPageSize()  // 每页文档数
  const setDocumentsPageSize = useSettingsStore.use.setDocumentsPageSize()  // 设置每页文档数

  // ==================== 分页状态 ====================
  // 当前页的文档列表（从分页 API 获取的数据）
  const [currentPageDocs, setCurrentPageDocs] = useState<DocStatusResponse[]>([])
  // 分页信息对象（当前页、每页数量、总数、总页数、是否有上/下页）
  const [pagination, setPagination] = useState<PaginationInfo>({
    page: 1,                    // 当前第 1 页
    page_size: documentsPageSize,  // 每页显示数量（来自用户设置）
    total_count: 0,             // 文档总数
    total_pages: 0,             // 总页数
    has_next: false,            // 是否有下一页
    has_prev: false             // 是否有上一页
  })
  // 各状态的文档计数（如 {all: 10, processed: 5, failed: 2, ...}）
  const [statusCounts, setStatusCounts] = useState<Record<string, number>>({ all: 0 })
  // 用 ref 镜像 statusCounts，让异步回调（如活动探测定时器）能读取最新值
  // 而不受闭包捕获的旧值影响。通过 useEffect 同步以满足 react-hooks/refs 规则
  const statusCountsRef = useRef(statusCounts)
  useEffect(() => {
    statusCountsRef.current = statusCounts  // 每次 statusCounts 变化时同步到 ref
  }, [statusCounts])
  // 是否正在刷新数据（用于显示加载指示器）
  const [isRefreshing, setIsRefreshing] = useState(false)

  // ==================== 排序状态 ====================
  const [sortField, setSortField] = useState<SortField>('updated_at')  // 默认按更新时间排序
  const [sortDirection, setSortDirection] = useState<SortDirection>('desc')  // 默认降序（最新的在前）

  // 文档状态筛选条件（all=全部, completed=已完成, failed=失败 等）
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');

  // 记住每个状态筛选器各自的页码（切换筛选时恢复之前的页码）
  const [pageByStatus, setPageByStatus] = useState<Record<StatusFilter, number>>({
    all: 1,        // "全部"筛选的页码
    completed: 1,  // "已完成"筛选的页码
    parse: 1,      // "解析中"筛选的页码
    analyze: 1,    // "分析中"筛选的页码
    process: 1,    // "处理中"筛选的页码
    failed: 1,     // "失败"筛选的页码
  });

  // ==================== 文档选择状态 ====================
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])  // 已选中的文档 ID 列表
  const isSelectionMode = selectedDocIds.length > 0  // 是否处于选择模式（有选中文档时为 true）

  // ==================== 轮询和刷新相关的 Ref ====================
  // 记录上一次的管道活动状态（用于检测状态变化）
  const prevPipelineActiveRef = useRef<boolean | undefined>(undefined);
  // 当前轮询定时器（setInterval 的返回值，用于清除）
  const pollingIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  // 当前正在执行的刷新 Promise（防止并发刷新）
  const activeRefreshPromiseRef = useRef<Promise<void> | null>(null);
  // 待处理的刷新请求（当前刷新完成后执行）
  const pendingRefreshRequestRef = useRef<RefreshRequest | null>(null);
  // 最新的刷新请求版本号（用于丢弃过时的请求）
  const latestRefreshRequestVersionRef = useRef(0);
  // 节流门控：所有自动触发的文档列表刷新都经过 refreshDocumentsThrottled()
  // 强制最小 2 秒的间隔，避免频繁请求服务器
  const lastPaginatedAtRef = useRef(0);  // 上次请求的时间戳
  const pendingPaginatedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);  // 待执行的延迟定时器
  // 活动探测：扫描/上传后触发的指数退避 /health 检查序列
  // 一旦 pipelineActive 变为 true 就停止，交给正常的 5秒轮询接管
  const probeTimersRef = useRef<ReturnType<typeof setTimeout>[] | null>(null);  // 探测定时器列表
  const probeActiveRef = useRef(false);  // 探测是否正在进行

  // 重试机制状态（仅通过 setRetryState 被熔断器读取）
  // 【什么是熔断器？】类似电路中的保险丝，连续失败多次后"断开"（停止请求），
  // 等待一段时间后再"闭合"（重试），避免服务器崩溃时客户端不断发请求
  const [, setRetryState] = useState({
    count: 0,              // 重试次数
    lastError: null as Error | null,  // 最后一次错误
    isBackingOff: false    // 是否正在退避等待
  });

  // 熔断器状态
  const [circuitBreakerState, setCircuitBreakerState] = useState({
    isOpen: false,                    // 熔断器是否断开（断开时停止请求）
    failureCount: 0,                  // 连续失败次数
    lastFailureTime: null as number | null,  // 上次失败时间
    nextRetryTime: null as number | null     // 下次允许重试的时间
  });


  // ==================== 文档选择操作 ====================
  // 处理单个文档的复选框变化（选中/取消选中）
  // 【什么是 useCallback？】缓存函数引用，避免每次渲染都创建新函数，提升性能
  const handleDocumentSelect = useCallback((docId: string, checked: boolean) => {
    setSelectedDocIds(prev => {
      if (checked) {
        return [...prev, docId]  // 选中：添加到列表末尾
      } else {
        return prev.filter(id => id !== docId)  // 取消：从列表中移除
      }
    })
  }, [])  // 空依赖 = 函数永远不会重新创建

  // 取消选择所有文档
  const handleDeselectAll = useCallback(() => {
    setSelectedDocIds([])  // 清空已选列表
  }, [])

  // 处理排序列点击（用户点击表头切换排序）
  const handleSort = (field: SortField) => {
    let actualField = field;

    // 点击第一列时，根据 showFileName 设置决定实际排序字段
    // （显示文件名时按 file_path 排序，否则按 id 排序）
    if (field === 'id') {
      actualField = showFileName ? 'file_path' : 'id';
    }

    // 切换排序方向：如果已经是当前字段且为降序，则切换为升序；否则设为降序
    const newDirection = (sortField === actualField && sortDirection === 'desc') ? 'asc' : 'desc';

    setSortField(actualField);      // 更新排序字段
    setSortDirection(newDirection); // 更新排序方向

    // 排序变化时重置到第 1 页
    setPagination(prev => ({ ...prev, page: 1 }));

    // 重置所有状态筛选器的页码记忆（因为排序影响所有筛选）
    setPageByStatus({
      all: 1,
      completed: 1,
      parse: 1,
      analyze: 1,
      process: 1,
      failed: 1,
    });
  };

  // 根据当前排序字段和方向对文档进行排序
  // 【什么是 useMemo？】缓存计算结果，只有依赖变化时才重新计算，避免每次渲染都重复排序
  const sortDocuments = useCallback((documents: DocStatusResponse[]) => {
    return [...documents].sort((a, b) => {  // 创建副本后排序（不修改原数组）
      let valueA, valueB;  // 用于比较的值

      // 根据排序字段获取比较值
      if (sortField === 'id' && showFileName) {
        // 显示文件名模式：按文件名排序
        valueA = getDisplayFileName(a);
        valueB = getDisplayFileName(b);
      } else if (sortField === 'id') {
        // 显示 ID 模式：按文档 ID 排序
        valueA = a.id;
        valueB = b.id;
      } else {
        // 日期字段：转换为时间戳数字进行比较
        valueA = new Date(a[sortField]).getTime();
        valueB = new Date(b[sortField]).getTime();
      }

      // 根据排序方向确定乘数（升序=1，降序=-1）
      const sortMultiplier = sortDirection === 'asc' ? 1 : -1;

      // 比较两个值：字符串用 localeCompare，数字用大小比较
      if (typeof valueA === 'string' && typeof valueB === 'string') {
        return sortMultiplier * valueA.localeCompare(valueB);  // 字符串按字典序
      } else {
        return sortMultiplier * (valueA > valueB ? 1 : valueA < valueB ? -1 : 0);  // 数字比较
      }
    });
  }, [sortField, sortDirection, showFileName]);  // 依赖变化时重新创建函数

  // 定义包含状态信息的文档类型（原始响应 + 状态字段）
  type DocStatusWithStatus = DocStatusResponse & { status: DocStatus };

  // 根据文档状态返回显示配置（标签文本 + 颜色样式）
  // 不同状态用不同颜色区分：绿=完成、紫=预处理、青=解析、靖=分析、蓝=处理、黄=等待、红=失败
  const getStatusDisplay = useCallback((status: DocStatus): StatusDisplayConfig => {
    switch (status) {
      case 'processed':  // 已完成
        return {
          labelKey: 'documentPanel.documentManager.status.completed',
          className: 'text-green-600'  // 绿色
        }
      case 'preprocessed':  // 已预处理
        return {
          labelKey: 'documentPanel.documentManager.status.preprocessed',
          className: 'text-purple-600'  // 紫色
        }
      case 'parsing':  // 解析中
        return {
          labelKey: 'documentPanel.documentManager.status.parsing',
          className: 'text-cyan-600'  // 青色
        }
      case 'analyzing':  // 分析中
        return {
          labelKey: 'documentPanel.documentManager.status.analyzing',
          className: 'text-indigo-600'  // 靖蓝色
        }
      case 'processing':  // 处理中
        return {
          labelKey: 'documentPanel.documentManager.status.processing',
          className: 'text-blue-600'  // 蓝色
        }
      case 'pending':  // 等待处理
        return {
          labelKey: 'documentPanel.documentManager.status.pending',
          className: 'text-yellow-600'  // 黄色
        }
      case 'failed':  // 失败
      default:  // 默认也显示为失败
        return {
          labelKey: 'documentPanel.documentManager.status.failed',
          className: 'text-red-600'  // 红色
        }
    }
  }, [])

  // ==================== 文档筛选和排序计算 ====================
  // 【什么是 useMemo？】缓存计算结果，只有依赖项变化时才重新计算，避免每次渲染都重复计算
  const filteredAndSortedDocs = useMemo(() => {
    // 优先使用分页 API 返回的当前页文档（保留后端排序顺序）
    if (currentPageDocs && currentPageDocs.length > 0) {
      return currentPageDocs.map(doc => ({
        ...doc,
        status: doc.status as DocStatus  // 类型断言：确保 status 是正确的类型
      })) as DocStatusWithStatus[];
    }

    // 回退到旧版 docs 结构（向后兼容）
    if (!docs) return null;

    // 创建扁平化的文档数组（将按状态分组的文档合并为一个列表）
    const allDocuments: DocStatusWithStatus[] = [];

    // 遍历每个状态分组，将匹配的文档添加到列表
    Object.entries(docs.statuses).forEach(([status, documents]) => {
      const fallbackStatus = status as DocStatus  // 备用状态

      for (const doc of documents ?? []) {  // ?? [] 防止 null/undefined
        const documentStatus = doc.status ?? fallbackStatus  // 优先用文档自己的状态

        // 只添加符合当前筛选条件的文档
        if (matchesStatusFilter(documentStatus, statusFilter)) {
          allDocuments.push({
            ...doc,
            status: documentStatus
          })
        }
      }
    })

    // 如果指定了排序字段和方向，对所有文档统一排序
    if (sortField && sortDirection) {
      return sortDocuments(allDocuments);
    }

    return allDocuments;  // 无排序时直接返回
  }, [currentPageDocs, docs, sortField, sortDirection, statusFilter, sortDocuments]);

  // ==================== 当前页选择状态计算 ====================
  // 当前页所有文档的 ID 列表
  const currentPageDocIds = useMemo(() => {
    return filteredAndSortedDocs?.map(doc => doc.id) || []
  }, [filteredAndSortedDocs])

  // 当前页中已被选中的文档数量
  const selectedCurrentPageCount = useMemo(() => {
    return currentPageDocIds.filter(id => selectedDocIds.includes(id)).length
  }, [currentPageDocIds, selectedDocIds])

  // 当前页是否全部被选中
  const isCurrentPageFullySelected = useMemo(() => {
    return currentPageDocIds.length > 0 && selectedCurrentPageCount === currentPageDocIds.length
  }, [currentPageDocIds, selectedCurrentPageCount])

  // 当前页是否有任何文档被选中
  const hasCurrentPageSelection = useMemo(() => {
    return selectedCurrentPageCount > 0
  }, [selectedCurrentPageCount])

  // 选择当前页所有文档
  const handleSelectCurrentPage = useCallback(() => {
    setSelectedDocIds(currentPageDocIds)  // 将当前页所有 ID 设为已选
  }, [currentPageDocIds])


  // 获取选择按钮的属性（文本、动作、图标）
  // 根据当前选择状态显示不同按钮：未选择→"选择当前页"，部分选择→"选择当前页"，全选→"取消全选"
  const getSelectionButtonProps = useCallback(() => {
    if (!hasCurrentPageSelection) {
      // 没有任何选择：显示"选择当前页"
      return {
        text: t('documentPanel.selectDocuments.selectCurrentPage', { count: currentPageDocIds.length }),
        action: handleSelectCurrentPage,
        icon: CheckSquareIcon  // 勾选图标
      }
    } else if (isCurrentPageFullySelected) {
      // 全部已选：显示"取消全选"
      return {
        text: t('documentPanel.selectDocuments.deselectAll', { count: currentPageDocIds.length }),
        action: handleDeselectAll,
        icon: XIcon  // 叉号图标
      }
    } else {
      // 部分选择：显示"选择当前页"
      return {
        text: t('documentPanel.selectDocuments.selectCurrentPage', { count: currentPageDocIds.length }),
        action: handleSelectCurrentPage,
        icon: CheckSquareIcon
      }
    }
  }, [hasCurrentPageSelection, isCurrentPageFullySelected, currentPageDocIds.length, handleSelectCurrentPage, handleDeselectAll, t])

  // ==================== 文档计数计算 ====================
  // 计算每个状态的文档数量（从旧版 docs 结构）
  const documentCounts = useMemo(() => {
    if (!docs) return { all: 0 } as Record<string, number>;  // 无文档时返回全 0

    const counts: Record<string, number> = { all: 0 };  // 初始化计数器

    // 遍历每个状态分组，统计数量
    Object.entries(docs.statuses).forEach(([status, documents]) => {
      counts[status] = documents.length;  // 该状态的文档数
      counts.all += documents.length;     // 累加到总数
    });

    return counts;
  }, [docs]);

  // 各状态的显示计数（优先用新版 statusCounts，回退到旧版 documentCounts）
  const completedCount = getCountValue(statusCounts, 'PROCESSED', 'processed') || documentCounts.completed || 0;
  const parseCount = getCountValue(statusCounts, 'PARSING', 'parsing') || documentCounts.parse || 0;
  const analyzeCount = getCountValue(statusCounts, 'ANALYZING', 'analyzing') || documentCounts.analyze || 0;
  const processCount = getCountValue(statusCounts, 'PROCESSING', 'processing') || documentCounts.process || 0;
  const failedCount = getCountValue(statusCounts, 'FAILED', 'failed') || documentCounts.failed || 0;

  // 存储上一次的状态指纹（用于检测状态计数是否变化）
  // 指纹是各状态桶计数的稳定摘要，与键名无关
  const prevStatusFingerprint = useRef('')

  // 将脉冲动画样式添加到页面（组件挂载时添加，卸载时移除）
  useEffect(() => {
    const style = document.createElement('style')  // 创建 <style> 元素
    style.textContent = pulseStyle  // 设置 CSS 内容
    document.head.appendChild(style)  // 添加到页面 <head>
    return () => {
      document.head.removeChild(style)  // 组件卸载时移除样式
    }
  }, [])  // 只执行一次

  // 卡片内容区域的 DOM 引用（用于滚动控制等）
  const cardContentRef = useRef<HTMLDivElement>(null);

  // ==================== 查询构建工具函数 ====================
  // 构建查询快照：将当前查询参数打包为一个对象（可覆盖部分参数）
  const buildQuerySnapshot = useCallback((
    overrides: Partial<QuerySnapshot> = {}  // 可选的覆盖参数
  ): QuerySnapshot => ({
    statusFilter: overrides.statusFilter ?? statusFilter,  // ?? 表示左边为 null/undefined 时用右边
    page: overrides.page ?? pagination.page,
    pageSize: overrides.pageSize ?? pagination.page_size,
    sortField: overrides.sortField ?? sortField,
    sortDirection: overrides.sortDirection ?? sortDirection
  }), [pagination.page, pagination.page_size, sortField, sortDirection, statusFilter])

  // 构建发送给后端的文档请求对象（将查询快照转换为 API 参数格式）
  const buildDocumentsRequest = useCallback((
    query: QuerySnapshot,       // 查询快照
    page: number = query.page   // 页码（默认用快照中的页码）
  ): DocumentsRequest => ({
    ...getStatusRequestFilters(query.statusFilter),  // 展开状态筛选参数
    page,                        // 页码
    page_size: query.pageSize,   // 每页数量
    sort_field: query.sortField, // 排序字段
    sort_direction: query.sortDirection  // 排序方向
  }), [])

  // 更新组件状态的工具函数（将 API 响应同步到各个 state）
  const updateComponentState = useCallback((response: any) => {
    setPagination(response.pagination);       // 更新分页信息
    setCurrentPageDocs(response.documents);   // 更新当前页文档
    setStatusCounts(response.status_counts);  // 更新状态计数
    // 同时更新旧版 docs 状态（向后兼容）
    setDocs(response.pagination.total_count > 0 ? buildLegacyDocs(response.documents) : null);
  }, []);


  // ==================== 错误分类和熔断器 ====================
  // 增强型错误分类：根据错误类型决定是否需要重试和是否显示提示
  const classifyError = useCallback((error: any) => {
    // 用户主动取消的请求：不重试、不提示
    if (error.name === 'AbortError') {
      return { type: 'cancelled', shouldRetry: false, shouldShowToast: false };
    }
    // 请求超时：可重试、显示提示
    if (error.message === 'Request timeout') {
      return { type: 'timeout', shouldRetry: true, shouldShowToast: true };
    }
    // 网络错误：可重试、显示提示
    if (error.message?.includes('Network Error') || error.code === 'NETWORK_ERROR') {
      return { type: 'network', shouldRetry: true, shouldShowToast: true };
    }
    // 服务器错误(5xx)：可重试、显示提示
    if (error.status >= 500) {
      return { type: 'server', shouldRetry: true, shouldShowToast: true };
    }
    // 客户端错误(4xx)：不重试（通常是参数错误）、显示提示
    if (error.status >= 400 && error.status < 500) {
      return { type: 'client', shouldRetry: false, shouldShowToast: true };
    }
    // 未知错误：默认可重试、显示提示
    return { type: 'unknown', shouldRetry: true, shouldShowToast: true };
  }, []);

  // 熔断器工具函数：检查熔断器是否断开（断开时拒绝新请求）
  const isCircuitBreakerOpen = useCallback(() => {
    if (!circuitBreakerState.isOpen) return false;  // 未断开，允许请求

    const now = Date.now();
    // 如果已过冷却时间，重置为"半开"状态（允许尝试一次）
    if (circuitBreakerState.nextRetryTime && now >= circuitBreakerState.nextRetryTime) {
      setCircuitBreakerState(prev => ({
        ...prev,
        isOpen: false,  // 关闭熔断器
        failureCount: Math.max(0, prev.failureCount - 1)  // 减少失败计数
      }));
      return false;  // 允许请求
    }

    return true;  // 仍在冷却期，拒绝请求
  }, [circuitBreakerState]);

  // 记录一次失败（增加失败计数，连续 3 次失败后断开熔断器）
  const recordFailure = useCallback((error: Error) => {
    const now = Date.now();
    setCircuitBreakerState(prev => {
      const newFailureCount = prev.failureCount + 1;  // 失败次数+1
      const shouldOpen = newFailureCount >= 3;  // 连续 3 次失败后断开

      return {
        isOpen: shouldOpen,  // 是否断开
        failureCount: newFailureCount,
        lastFailureTime: now,
        // 下次重试时间：指数退避（2^n 秒），失败越多等待越久
        nextRetryTime: shouldOpen ? now + (Math.pow(2, newFailureCount) * 1000) : null
      };
    });

    // 同时更新重试状态
    setRetryState(prev => ({
      count: prev.count + 1,
      lastError: error,
      isBackingOff: true
    }));
  }, []);

  // 记录一次成功（重置熔断器和重试状态）
  const recordSuccess = useCallback(() => {
    setCircuitBreakerState({
      isOpen: false,
      failureCount: 0,
      lastFailureTime: null,
      nextRetryTime: null
    });

    setRetryState({
      count: 0,
      lastError: null,
      isBackingOff: false
    });
  }, []);

  // 处理每页数量变化：更新状态并保存到 Store
  const handlePageSizeChange = useCallback((newPageSize: number) => {
    if (newPageSize === pagination.page_size) return;  // 没有变化则跳过

    // 保存新的每页数量到 Store（持久化用户偏好）
    setDocumentsPageSize(newPageSize);

    // 每页数量变化时重置所有筛选器到第 1 页
    setPageByStatus({
      all: 1,
      completed: 1,
      parse: 1,
      analyze: 1,
      process: 1,
      failed: 1,
    });

    setPagination(prev => ({ ...prev, page: 1, page_size: newPageSize }));
  }, [pagination.page_size, setDocumentsPageSize]);

  // ==================== 核心刷新逻辑 ====================
  // 执行实际的刷新请求（调用 API 获取文档列表并更新状态）
  const runRefreshRequest = useCallback(async (refreshRequest: RefreshRequest) => {
    try {
      if (!isMountedRef.current) return;  // 组件已卸载则跳过

      setIsRefreshing(true);  // 开始加载

      const { query, requestVersion } = refreshRequest
      // 检查请求是否过时（版本号不匹配说明有更新的请求已发出）
      const isStaleRequest = () => requestVersion !== latestRefreshRequestVersionRef.current

      if (refreshRequest.type === 'manual') {
        // 手动刷新：用户点击刷新按钮，从第 1 页开始
        const request = buildDocumentsRequest(query, 1)
        const response = await getDocumentsPaginatedWithTimeout(request)

        if (!isMountedRef.current || isStaleRequest()) return;  // 过时则丢弃结果

        // 如果文档总数小于每页数量，自动调整每页数量为 10
        if (response.pagination.total_count < query.pageSize && query.pageSize !== 10) {
          handlePageSizeChange(10);
        } else {
          // 正常更新状态
          setPagination(response.pagination);
          setCurrentPageDocs(response.documents);
          setStatusCounts(response.status_counts);

          // 构建旧版格式的文档数据（向后兼容）
          const legacyDocs: DocsStatusesResponse = {
            statuses: {
              processed: response.documents.filter(doc => doc.status === 'processed'),
              preprocessed: response.documents.filter(doc => doc.status === 'preprocessed'),
              processing: response.documents.filter(doc => doc.status === 'processing'),
              pending: response.documents.filter(doc => doc.status === 'pending'),
              failed: response.documents.filter(doc => doc.status === 'failed')
            }
          };

          if (response.pagination.total_count > 0) {
            setDocs(legacyDocs);
          } else {
            setDocs(null);  // 无文档时设为 null
          }
        }
      } else {
        // 智能刷新：自动轮询，获取指定页的数据
        const { customTimeout } = refreshRequest;
        const pageToFetch = query.page;
        const request = buildDocumentsRequest(query, pageToFetch)
        const response = await getDocumentsPaginatedWithTimeout(request, customTimeout)

        if (!isMountedRef.current || isStaleRequest()) return;

        // 边界情况处理：目标页无数据但总数 > 0（可能文档被删除）
        if (response.documents.length === 0 && response.pagination.total_count > 0) {
          const lastPage = Math.max(1, response.pagination.total_pages);  // 回退到最后一页

          if (pageToFetch !== lastPage) {
            // 重新请求最后一页的数据
            const lastPageRequest = buildDocumentsRequest(query, lastPage)
            const lastPageResponse = await getDocumentsPaginatedWithTimeout(
              lastPageRequest,
              customTimeout
            )

            if (!isMountedRef.current || isStaleRequest()) return;

            setPageByStatus(prev => ({ ...prev, [query.statusFilter]: lastPage }));
            updateComponentState(lastPageResponse);
            return;
          }
        }

        // 更新页码记忆和组件状态
        setPageByStatus(prev => (
          prev[query.statusFilter] === pageToFetch
            ? prev  // 页码未变则不更新
            : { ...prev, [query.statusFilter]: pageToFetch }
        ));
        updateComponentState(response);
      }

    } catch (err) {
      // 错误处理：分类错误并决定是否显示提示和记录失败
      if (isMountedRef.current) {
        const errorClassification = classifyError(err);

        if (errorClassification.shouldShowToast) {
          toast.error(t('documentPanel.documentManager.errors.loadFailed', { error: errorMessage(err) }));
        }

        if (errorClassification.shouldRetry) {
          recordFailure(err as Error);  // 记录失败（触发熔断器）
        }
      }
    } finally {
      // 无论成功或失败，都结束加载状态
      if (isMountedRef.current) {
        setIsRefreshing(false);
      }
    }
  }, [
    t,
    updateComponentState,
    classifyError,
    recordFailure,
    handlePageSizeChange,
    buildDocumentsRequest
  ]);

  // 刷新请求队列：确保同一时间只有一个刷新在执行，后续请求排队等待
  // 【设计模式】这是"请求合并"模式：多个快速连续的刷新请求会被合并为一次执行
  const enqueueRefresh = useCallback(async (refreshRequest: RefreshRequest) => {
    // 如果已有刷新在执行，将新请求存入待处理槽并等待当前刷新完成
    if (activeRefreshPromiseRef.current) {
      pendingRefreshRequestRef.current = refreshRequest;  // 覆盖待处理请求（只保留最新的）
      await activeRefreshPromiseRef.current;  // 等待当前刷新完成
      return;
    }

    // 创建刷新循环：执行当前请求，然后检查是否有待处理请求，有则继续执行
    const refreshLoopPromise = (async () => {
      let nextRequest: RefreshRequest | null = refreshRequest;

      while (nextRequest) {
        pendingRefreshRequestRef.current = null;  // 清空待处理槽
        await runRefreshRequest(nextRequest);     // 执行刷新
        nextRequest = pendingRefreshRequestRef.current;  // 检查是否有新请求
      }
    })();

    activeRefreshPromiseRef.current = refreshLoopPromise;  // 记录当前活动的 Promise

    try {
      await refreshLoopPromise;  // 等待循环完成
    } finally {
      // 清理：只有当当前 Promise 仍是活动的才清除
      if (activeRefreshPromiseRef.current === refreshLoopPromise) {
        activeRefreshPromiseRef.current = null;
      }
      pendingRefreshRequestRef.current = null;
    }
  }, [runRefreshRequest]);

  // 智能刷新函数：处理所有边界情况（页码越界、数据变化等）
  const handleIntelligentRefresh = useCallback(async (
    targetPage?: number,      // 目标页码（可选）
    resetToFirst?: boolean,   // 是否重置到第 1 页
    customTimeout?: number    // 自定义超时时间
  ) => {
    const page = resetToFirst ? 1 : (targetPage || pagination.page)  // 确定目标页
    const query = buildQuerySnapshot({ page })  // 构建查询快照
    const requestVersion = latestRefreshRequestVersionRef.current  // 当前版本号

    await enqueueRefresh({
      type: 'intelligent',
      query,
      customTimeout,
      requestVersion
    });
  }, [buildQuerySnapshot, enqueueRefresh, pagination.page]);

  // 节流门控：任何想要刷新文档列表的调用都经过这里
  // 如果距离上次请求已过 >= 2秒，立即执行；否则安排一个延迟调用
  // 【什么是节流？】限制函数执行频率，如"每 2 秒最多执行一次"，避免频繁请求服务器
  const refreshDocumentsThrottled = useCallback(() => {
    // 实际执行刷新的内部函数
    const fire = () => {
      lastPaginatedAtRef.current = Date.now()  // 记录本次请求时间
      handleIntelligentRefresh().catch((err) => {
        console.error('Throttled document refresh failed:', err)
      })
    }
    const gap = Date.now() - lastPaginatedAtRef.current  // 计算距上次请求的时间差
    if (gap >= 2000) {
      fire()  // 已过 2 秒，立即执行
      return
    }
    if (pendingPaginatedTimerRef.current !== null) return  // 已有待执行的定时器，跳过
    // 记录当前版本号，如果等待期间版本变化则丢弃此次调用
    const versionAtSchedule = latestRefreshRequestVersionRef.current
    // 安排一个延迟调用，在 2 秒边界时执行
    pendingPaginatedTimerRef.current = setTimeout(() => {
      pendingPaginatedTimerRef.current = null
      if (!isMountedRef.current) return  // 组件已卸载则跳过
      if (versionAtSchedule !== latestRefreshRequestVersionRef.current) return  // 版本已变则丢弃
      fire()
    }, 2000 - gap)  // 延迟时间 = 2秒 - 已经过的时间
  }, [handleIntelligentRefresh]);

  // 活动探测：扫描/上传后触发的指数退避 /health 检查序列
  // 【什么是指数退避？】每次等待时间翻倍（0s、1s、2s、4s、8s、16s），避免频繁请求
  // 一旦 pipelineActive 变为 true 就停止，交给正常的 5秒轮询接管
  const startActivityProbe = useCallback((reason: string) => {
    // 取消已有的探测定时器（重新进入时重置为 t=0）
    if (probeTimersRef.current) {
      probeTimersRef.current.forEach((id) => clearTimeout(id))
      probeTimersRef.current = null
    }
    probeActiveRef.current = true  // 标记探测开始
    const timers: ReturnType<typeof setTimeout>[] = []  // 收集所有定时器 ID
    // 探测时间表：0ms、1s、2s、4s、8s、16s（指数退避）
    const probeSchedule = [0, 1000, 2000, 4000, 8000, 16000] as const
    // 在哪些时间点触发文档刷新
    const refreshAt = new Set<number>([0, 2000, 4000, 8000, 16000])
    // 清理函数：取消所有定时器并重置状态
    const cleanup = () => {
      timers.forEach((id) => clearTimeout(id))
      if (probeTimersRef.current === timers) {
        probeTimersRef.current = null
        probeActiveRef.current = false
      }
    }
    // 为每个时间点创建一个定时器
    probeSchedule.forEach((delay, index) => {
      const id = setTimeout(async () => {
        if (!isMountedRef.current) {  // 组件已卸载则清理并退出
          cleanup()
          return
        }
        try {
          // 调用后端 /health 接口检查管道状态
          await useBackendState.getState().check()
        } catch (err) {
          console.error(`Activity probe (${reason}) check failed:`, err)
        }
        if (!isMountedRef.current) {
          cleanup()
          return
        }
        // 在指定时间点触发文档列表刷新
        if (refreshAt.has(delay)) {
          refreshDocumentsThrottled()
        }
        // 停止条件（按优先级）：
        // 1. 管道活动且文档列表已更新 → 5秒轮询接管
        // 2. 管道不活动且不是第一次检查 → 扫描/上传未实际启动工作
        // 3. 最后一个时间点 → 时间预算用尽
        const active = useBackendState.getState().pipelineActive
        const docsActive = hasActiveDocumentsStatus(statusCountsRef.current)
        const isLast = index === probeSchedule.length - 1
        const stop = (active && docsActive) || (!active && index > 0) || isLast
        if (stop) {
          cleanup()  // 停止探测
        }
      }, delay)
      timers.push(id)  // 收集定时器 ID
    })
    probeTimersRef.current = timers  // 保存所有定时器引用
  }, [refreshDocumentsThrottled]);

  // ==================== 数据获取和轮询 ====================
  // 分页获取文档数据（更新分页状态并触发智能刷新）
  const fetchPaginatedDocuments = useCallback(async (
    page: number,                    // 目标页码
    pageSize: number,                // 每页数量
    currentStatusFilter: StatusFilter  // 当前状态筛选
  ) => {
    // 更新分页状态
    setPagination(prev => ({ ...prev, page, page_size: pageSize }));

    // 使用智能刷新获取数据
    await enqueueRefresh({
      type: 'intelligent',
      query: buildQuerySnapshot({
        page,
        pageSize,
        statusFilter: currentStatusFilter
      }),
      requestVersion: latestRefreshRequestVersionRef.current
    });
  }, [buildQuerySnapshot, enqueueRefresh]);

  // 旧版获取文档函数（向后兼容，使用当前分页参数）
  const fetchDocuments = useCallback(async () => {
    await fetchPaginatedDocuments(pagination.page, pagination.page_size, statusFilter);
  }, [fetchPaginatedDocuments, pagination.page, pagination.page_size, statusFilter]);

  // 清除当前轮询定时器（停止自动刷新）
  const clearPollingInterval = useCallback(() => {
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current);  // 清除 setInterval
      pollingIntervalRef.current = null;
    }
  }, []);

  // 启动指定间隔的轮询（定时自动刷新文档列表）
  const startPollingInterval = useCallback((intervalMs: number) => {
    clearPollingInterval();  // 先清除旧的定时器

    // 创建新的定时器，每隔 intervalMs 毫秒执行一次
    pollingIntervalRef.current = setInterval(() => {
      if (!isMountedRef.current) return;  // 组件已卸载则跳过
      if (isCircuitBreakerOpen()) return;  // 熔断器断开则跳过
      // 通过节流门控刷新文档列表
      refreshDocumentsThrottled();
      recordSuccess();  // 记录成功（重置熔断器）
    }, intervalMs);
  }, [refreshDocumentsThrottled, clearPollingInterval, isCircuitBreakerOpen, recordSuccess]);

  // 扫描新文档：调用后端 API 扫描输入目录中的新文件
  const scanDocuments = useCallback(async () => {
    try {
      if (!isMountedRef.current) return;  // 组件已卸载则跳过

      // 调用扫描 API
      const { status, message } = await scanNewDocuments();

      if (!isMountedRef.current) return;

      toast.message(message || status);  // 显示扫描结果提示

      if (status === 'scanning_started') {
        // 扫描已开始：启动活动探测（快速检查管道状态变化）
        startActivityProbe('scan');
      } else {
        // 扫描被跳过（管道忙碌）：单次检查+刷新即可
        useBackendState.getState().check().catch(() => undefined);
        refreshDocumentsThrottled();
      }
    } catch (err) {
      if (isMountedRef.current) {
        toast.error(t('documentPanel.documentManager.errors.scanFailed', { error: errorMessage(err) }));
      }
    }
  }, [t, startActivityProbe, refreshDocumentsThrottled])

  // 手动刷新：用户点击刷新按钮时调用
  const handleManualRefresh = useCallback(async () => {
    await enqueueRefresh({
      type: 'manual',  // 手动类型（从第 1 页开始）
      query: buildQuerySnapshot(),
      requestVersion: latestRefreshRequestVersionRef.current
    });
  }, [buildQuerySnapshot, enqueueRefresh]);

  // 当分页/筛选/排序参数变化时，增加请求版本号（使旧请求失效）
  useEffect(() => {
    latestRefreshRequestVersionRef.current += 1
  }, [pagination.page, pagination.page_size, statusFilter, sortField, sortDirection])

  // 监听管道活动状态变化，触发立即刷新
  // 轮询间隔由下方的主轮询 useEffect 统一调整
  useEffect(() => {
    // 只有状态真正变化时才触发（排除初始渲染）
    if (prevPipelineActiveRef.current !== undefined && prevPipelineActiveRef.current !== pipelineActive) {
      if (currentTab === 'documents' && health && isMountedRef.current) {
        refreshDocumentsThrottled();  // 立即刷新文档列表
      }
    }
    prevPipelineActiveRef.current = pipelineActive;  // 记录当前状态
  }, [
    pipelineActive,
    currentTab,
    health,
    refreshDocumentsThrottled
  ]);

  // ==================== 智能轮询设置 ====================
  // 根据文档状态动态调整轮询间隔：
  // - 有活动文档或管道忙碌 → 5秒快速轮询（及时更新状态）
  // - 无活动文档 → 30秒慢速轮询（节省资源）
  useEffect(() => {
    // 不在文档标签页或后端不健康时停止轮询
    if (currentTab !== 'documents' || !health) {
      clearPollingInterval();
      return
    }

    // 判断是否有活动文档（待处理/解析中/分析中/处理中）
    const hasActiveDocuments = hasActiveDocumentsStatus(statusCounts);
    // 确定轮询间隔：有活动=5秒，无活动=30秒
    const pollingInterval = (hasActiveDocuments || pipelineActive) ? 5000 : 30000;

    startPollingInterval(pollingInterval);  // 启动轮询

    // 清理函数：依赖变化或组件卸载时清除定时器
    return () => {
      clearPollingInterval();
    }
  }, [health, t, currentTab, statusCounts, pipelineActive, startPollingInterval, clearPollingInterval])

  // 监听文档数据变化，检查状态计数是否改变，必要时触发健康检查
  useEffect(() => {
    if (!docs) return;  // 无文档时跳过

    // 构建状态指纹：每个状态桶的计数摘要（排序保证稳定性）
    const fingerprint = Object.entries(docs.statuses)
      .map(([key, list]) => `${key}:${list?.length || 0}`)
      .sort()
      .join('|')

    // 如果指纹变化且组件仍挂载且探测未运行，触发健康检查
    if (fingerprint !== prevStatusFingerprint.current && isMountedRef.current && !probeActiveRef.current) {
      useBackendState.getState().check()
    }

    // 始终更新指纹快照
    prevStatusFingerprint.current = fingerprint
  }, [docs]);

  // ==================== 页面和筛选变化处理 ====================
  // 处理页码变化（只更新状态，实际数据获取由中央 useEffect 触发）
  const handlePageChange = useCallback((newPage: number) => {
    if (newPage === pagination.page) return;  // 页码未变则跳过

    // 保存当前筛选器的新页码
    setPageByStatus(prev => ({ ...prev, [statusFilter]: newPage }));
    setPagination(prev => ({ ...prev, page: newPage }));
  }, [pagination.page, statusFilter]);

  // 处理状态筛选变化（切换筛选时保存/恢复各自的页码）
  const handleStatusFilterChange = useCallback((newStatusFilter: StatusFilter) => {
    if (newStatusFilter === statusFilter) return;  // 筛选未变则跳过

    // 保存当前筛选器的页码
    setPageByStatus(prev => ({ ...prev, [statusFilter]: pagination.page }));

    // 获取新筛选器之前保存的页码
    const newPage = pageByStatus[newStatusFilter];

    // 更新筛选条件并恢复页码
    setStatusFilter(newStatusFilter);
    setPagination(prev => ({ ...prev, page: newPage }));
  }, [statusFilter, pagination.page, pageByStatus]);

  // 文档删除后的回调：清空选择并重置轮询
  const handleDocumentsDeleted = useCallback(async () => {
    setSelectedDocIds([])  // 清空已选文档

    // 延迟 1 秒重置健康检查定时器（避免竞态条件）
    useBackendState.getState().resetHealthCheckTimerDelayed(1000)

    // 2 秒后开始快速轮询（确认删除操作已完成）
    startPollingInterval(2000)
  }, [startPollingInterval])

  // 文档清空后的回调：重置所有状态并刷新
  const handleDocumentsCleared = useCallback(async () => {
    clearPollingInterval();  // 停止当前轮询

    // 重置状态计数为全 0
    setStatusCounts({
      all: 0,
      processed: 0,
      preprocessed: 0,
      parsing: 0,
      analyzing: 0,
      processing: 0,
      pending: 0,
      failed: 0
    });

    // 立即刷新一次（确认清空操作已完成）
    if (isMountedRef.current) {
      try {
        await fetchDocuments();
      } catch (err) {
        console.error('Error fetching documents after clear:', err);
      }
    }

    // 设置空闲轮询间隔（30 秒，因为文档已清空）
    if (currentTab === 'documents' && health && isMountedRef.current) {
      startPollingInterval(30000);
    }
  }, [clearPollingInterval, setStatusCounts, fetchDocuments, currentTab, health, startPollingInterval])


  // ==================== 渲染时状态同步 ====================
  // 处理 showFileName 变化：如果当前按第一列排序，切换排序字段
  // 【渲染时比较】不用 useEffect 而是在渲染期间直接检测变化，避免级联渲染
  const [previousShowFileName, setPreviousShowFileName] = useState(showFileName)
  if (showFileName !== previousShowFileName) {
    setPreviousShowFileName(showFileName)  // 更新"上一次"的值
    // 如果当前按 id 或 file_path 排序，切换为对应的字段
    if (sortField === 'id' || sortField === 'file_path') {
      const newSortField = showFileName ? 'file_path' : 'id';
      if (sortField !== newSortField) {
        setSortField(newSortField);
      }
    }
  }

  // 当页码/筛选/排序变化时重置选择状态（渲染时比较）
  const [previousSelectionDeps, setPreviousSelectionDeps] = useState({
    page: pagination.page,
    statusFilter,
    sortField,
    sortDirection
  })
  if (
    previousSelectionDeps.page !== pagination.page ||
    previousSelectionDeps.statusFilter !== statusFilter ||
    previousSelectionDeps.sortField !== sortField ||
    previousSelectionDeps.sortDirection !== sortDirection
  ) {
    // 更新快照并清空选择（因为文档列表已变化，旧的选择不再有效）
    setPreviousSelectionDeps({
      page: pagination.page,
      statusFilter,
      sortField,
      sortDirection
    })
    setSelectedDocIds([])  // 清空已选文档
  }

  // ==================== 中央数据获取 Effect ====================
  // 这是真正的副作用（网络请求）：当标签页/分页/筛选/排序变化时获取数据
  // 【什么是副作用？】与外部系统交互的操作（如网络请求、定时器），必须在 useEffect 中执行
  useEffect(() => {
    if (currentTab === 'documents') {  // 只在文档标签页时获取数据
      // eslint-disable-next-line react-hooks/set-state-in-effect
      fetchPaginatedDocuments(pagination.page, pagination.page_size, statusFilter);
    }
  }, [
    currentTab,           // 标签页变化
    pagination.page,      // 页码变化
    pagination.page_size, // 每页数量变化
    statusFilter,         // 筛选变化
    sortField,            // 排序字段变化
    sortDirection,        // 排序方向变化
    fetchPaginatedDocuments  // 获取函数本身
  ]);

  // ==================== JSX 渲染：组件的视觉输出 ====================
  // 【什么是 JSX？】React 的模板语法，看起来像 HTML 但实际是 JavaScript
  return (
    // 最外层卡片容器（占满整个文档标签页区域）
    <Card className="!rounded-none !overflow-hidden flex flex-col h-full min-h-0">
      {/* 卡片头部：显示标题 */}
      <CardHeader className="py-2 px-6">
        <CardTitle className="text-lg">{t('documentPanel.documentManager.title')}</CardTitle>
      </CardHeader>
      {/* 卡片内容区域 */}
      <CardContent className="flex-1 flex flex-col min-h-0 overflow-auto">
        {/* 工具栏：扫描按钮 + 分页控制 + 操作按钮 */}
        <div className="flex justify-between items-center gap-2 mb-2">
          {/* 左侧：扫描和管道状态按钮 */}
          <div className="flex gap-2">
            {/* 扫描新文档按钮：扫描输入目录中的新文件 */}
            <Button
              variant="outline"
              onClick={scanDocuments}
              side="bottom"
              tooltip={t('documentPanel.documentManager.scanTooltip')}
              size="sm"
            >
              <RefreshCwIcon /> {t('documentPanel.documentManager.scanButton')}
            </Button>
            {/* 管道状态按钮：查看后台处理管道的详细状态 */}
            {/* 管道忙碌时显示红色脉冲动画（pipeline-busy 类） */}
            <Button
              variant="outline"
              onClick={() => setShowPipelineStatus(true)}
              side="bottom"
              tooltip={t('documentPanel.documentManager.pipelineStatusTooltip')}
              size="sm"
              className={cn(
                pipelineActive && 'pipeline-busy'
              )}
            >
              <ActivityIcon /> {t('documentPanel.documentManager.pipelineStatusButton')}
            </Button>
          </div>

          {/* 中间：分页控制（仅当总页数 > 1 时显示） */}
          {pagination.total_pages > 1 && (
            <PaginationControls
              currentPage={pagination.page}
              totalPages={pagination.total_pages}
              pageSize={pagination.page_size}
              totalCount={pagination.total_count}
              onPageChange={handlePageChange}
              onPageSizeChange={handlePageSizeChange}
              isLoading={isRefreshing}
              compact={true}
            />
          )}

          {/* 右侧：操作按钮组（删除/选择/清空/上传/管道状态） */}
          <div className="flex gap-2">
            {/* 选择模式下显示删除按钮 */}
            {isSelectionMode && (
              <DeleteDocumentsDialog
                selectedDocIds={selectedDocIds}
                onDocumentsDeleted={handleDocumentsDeleted}
              />
            )}
            {/* 选择模式且有选择时显示选择/取消按钮；否则显示清空按钮 */}
            {isSelectionMode && hasCurrentPageSelection ? (
              (() => {
                const buttonProps = getSelectionButtonProps();
                const IconComponent = buttonProps.icon;
                return (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={buttonProps.action}
                    side="bottom"
                    tooltip={buttonProps.text}
                  >
                    <IconComponent className="h-4 w-4" />
                    {buttonProps.text}
                  </Button>
                );
              })()
            ) : !isSelectionMode ? (
              <ClearDocumentsDialog onDocumentsCleared={handleDocumentsCleared} />
            ) : null}
            {/* 上传文档对话框：上传成功后启动活动探测 */}
            <UploadDocumentsDialog
              onUploadBatchAccepted={() => startActivityProbe('upload')}
              onDocumentsUploaded={async () => { refreshDocumentsThrottled() }}
            />
            {/* 管道状态对话框：显示后台处理管道的实时状态 */}
            <PipelineStatusDialog
              open={showPipelineStatus}
              onOpenChange={setShowPipelineStatus}
            />
          </div>
        </div>

        {/* 文档列表卡片（包含筛选按钮和表格） */}
        <Card className="flex-1 flex flex-col border rounded-md min-h-0 mb-2">
          {/* 列表头部：标题 + 状态筛选按钮 + 文件名切换 */}
          <CardHeader className="flex-none py-2 px-4">
            <div className="flex justify-between items-center">
              <CardTitle>{t('documentPanel.documentManager.uploadedTitle')}</CardTitle>
              {/* 状态筛选按钮组：全部/已完成/解析/分析/处理/失败 */}
              <div className="flex items-center gap-2">
                <div className="flex gap-1" dir={i18n.dir()}>
                  {/* "全部"筛选按钮 */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'all' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('all')}
                    disabled={isRefreshing}
                    className={cn(
                      statusFilter === 'all' && 'bg-gray-100 dark:bg-gray-900 font-medium border border-gray-400 dark:border-gray-500 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.all')} ({statusCounts.all || documentCounts.all})
                  </Button>
                  {/* "已完成"筛选按钮（绿色） */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'completed' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('completed')}
                    disabled={isRefreshing}
                    className={cn(
                      completedCount > 0 ? 'text-green-600' : 'text-gray-500',
                      statusFilter === 'completed' && 'bg-green-100 dark:bg-green-900/30 font-medium border border-green-400 dark:border-green-600 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.completed')} ({completedCount})
                  </Button>
                  {/* "解析中"筛选按钮（青色） */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'parse' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('parse')}
                    disabled={isRefreshing}
                    className={cn(
                      parseCount > 0 ? 'text-cyan-600' : 'text-gray-500',
                      statusFilter === 'parse' && 'bg-cyan-100 dark:bg-cyan-900/30 font-medium border border-cyan-400 dark:border-cyan-600 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.parse')} ({parseCount})
                  </Button>
                  {/* "分析中"筛选按钮（靖蓝色） */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'analyze' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('analyze')}
                    disabled={isRefreshing}
                    className={cn(
                      analyzeCount > 0 ? 'text-indigo-600' : 'text-gray-500',
                      statusFilter === 'analyze' && 'bg-indigo-100 dark:bg-indigo-900/30 font-medium border border-indigo-400 dark:border-indigo-600 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.analyze')} ({analyzeCount})
                  </Button>
                  {/* "处理中"筛选按钮（蓝色） */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'process' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('process')}
                    disabled={isRefreshing}
                    className={cn(
                      processCount > 0 ? 'text-blue-600' : 'text-gray-500',
                      statusFilter === 'process' && 'bg-blue-100 dark:bg-blue-900/30 font-medium border border-blue-400 dark:border-blue-600 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.process')} ({processCount})
                  </Button>
                  {/* "失败"筛选按钮（红色） */}
                  <Button
                    size="sm"
                    variant={statusFilter === 'failed' ? 'secondary' : 'outline'}
                    onClick={() => handleStatusFilterChange('failed')}
                    disabled={isRefreshing}
                    className={cn(
                      failedCount > 0 ? 'text-red-600' : 'text-gray-500',
                      statusFilter === 'failed' && 'bg-red-100 dark:bg-red-900/30 font-medium border border-red-400 dark:border-red-600 shadow-sm'
                    )}
                  >
                    {t('documentPanel.documentManager.filters.failed')} ({failedCount})
                  </Button>
                </div>
                {/* 手动刷新按钮 */}
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleManualRefresh}
                  disabled={isRefreshing}
                  side="bottom"
                  tooltip={t('documentPanel.documentManager.refreshTooltip')}
                >
                  <RotateCcwIcon className="h-4 w-4" />
                </Button>
              </div>
              {/* 文件名显示切换：在文档 ID 和文件名之间切换显示 */}
              <div className="flex items-center gap-2">
                <label
                  htmlFor="toggle-filename-btn"
                  className="text-sm text-gray-500"
                >
                  {t('documentPanel.documentManager.fileNameLabel')}
                </label>
                <Button
                  id="toggle-filename-btn"
                  variant="outline"
                  size="sm"
                  onClick={() => setShowFileName(!showFileName)}
                  className="border-gray-200 dark:border-gray-700 hover:bg-gray-100 dark:hover:bg-gray-800"
                >
                  {showFileName
                    ? t('documentPanel.documentManager.hideButton')
                    : t('documentPanel.documentManager.showButton')
                  }
                </Button>
              </div>
            </div>
            <CardDescription aria-hidden="true" className="hidden">{t('documentPanel.documentManager.uploadedDescription')}</CardDescription>
          </CardHeader>

          {/* 文档表格区域 */}
          <CardContent className="min-h-0 flex-1 relative p-0" ref={cardContentRef}>
            {/* 无文档时显示空状态卡片 */}
            {!docs && (
              <div className="absolute inset-0 min-h-0 p-0">
                <EmptyCard
                  title={t('documentPanel.documentManager.emptyTitle')}
                  description={t('documentPanel.documentManager.emptyDescription')}
                />
              </div>
            )}
            {/* 有文档时显示表格 */}
            {docs && (
              <div className="absolute inset-0 flex min-h-0 flex-col p-0">
                <div className="absolute inset-[-1px] flex flex-col p-0 border rounded-md border-gray-200 dark:border-gray-700 overflow-hidden">
                  <TooltipProvider>
                    {/* 文档列表表格 */}
                    <Table className="w-full">
                      {/* 表头：列名（可点击排序） */}
                      <TableHeader className="sticky top-0 bg-background z-10 shadow-sm">
                        <TableRow className="border-b bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/75 shadow-[inset_0_-1px_0_rgba(0,0,0,0.1)]">
                          <TableHead
                            onClick={() => handleSort('id')}
                            className="cursor-pointer hover:bg-gray-200 dark:hover:bg-gray-800 select-none"
                          >
                            <div className="flex items-center">
                              {showFileName
                                ? t('documentPanel.documentManager.columns.fileName')
                                : t('documentPanel.documentManager.columns.id')
                              }
                              {((sortField === 'id' && !showFileName) || (sortField === 'file_path' && showFileName)) && (
                                <span className="ml-1">
                                  {sortDirection === 'asc' ? <ArrowUpIcon size={14} /> : <ArrowDownIcon size={14} />}
                                </span>
                              )}
                            </div>
                          </TableHead>
                          <TableHead>{t('documentPanel.documentManager.columns.summary')}</TableHead>
                          <TableHead>{t('documentPanel.documentManager.columns.status')}</TableHead>
                          <TableHead>{t('documentPanel.documentManager.columns.length')}</TableHead>
                          <TableHead>{t('documentPanel.documentManager.columns.chunks')}</TableHead>
                          <TableHead
                            onClick={() => handleSort('created_at')}
                            className="cursor-pointer hover:bg-gray-200 dark:hover:bg-gray-800 select-none"
                          >
                            <div className="flex items-center">
                              {t('documentPanel.documentManager.columns.created')}
                              {sortField === 'created_at' && (
                                <span className="ml-1">
                                  {sortDirection === 'asc' ? <ArrowUpIcon size={14} /> : <ArrowDownIcon size={14} />}
                                </span>
                              )}
                            </div>
                          </TableHead>
                          <TableHead
                            onClick={() => handleSort('updated_at')}
                            className="cursor-pointer hover:bg-gray-200 dark:hover:bg-gray-800 select-none"
                          >
                            <div className="flex items-center">
                              {t('documentPanel.documentManager.columns.updated')}
                              {sortField === 'updated_at' && (
                                <span className="ml-1">
                                  {sortDirection === 'asc' ? <ArrowUpIcon size={14} /> : <ArrowDownIcon size={14} />}
                                </span>
                              )}
                            </div>
                          </TableHead>
                          <TableHead className="w-16 text-center">
                            {t('documentPanel.documentManager.columns.select')}
                          </TableHead>
                        </TableRow>
                      </TableHeader>
                      {/* 表体：文档数据行 */}
                      <TableBody className="text-sm overflow-auto">
                        {/* 遍历筛选和排序后的文档列表，每个文档生成一行 */}
                        {filteredAndSortedDocs && filteredAndSortedDocs.map((doc) => (
                          <TableRow key={doc.id}>  {/* key 是 React 用于追踪列表项的唯一标识 */}
                            {/* 第 1 列：文件名/ID（带工具提示显示完整路径） */}
                            <TableCell className="truncate font-mono overflow-visible max-w-[250px]">
                              {showFileName ? (
                                <>
                                  <Tooltip>
                                    <TooltipTrigger asChild>
                                      <div className="truncate">
                                        {getDisplayFileName(doc, 30)}
                                      </div>
                                    </TooltipTrigger>
                                    <TooltipContent side="top" className="max-w-2xl">
                                      {doc.file_path}
                                    </TooltipContent>
                                  </Tooltip>
                                  <div className="text-xs text-gray-500">{doc.id}</div>
                                </>
                              ) : (
                                <Tooltip>
                                  <TooltipTrigger asChild>
                                    <div className="truncate">
                                      {doc.id}
                                    </div>
                                  </TooltipTrigger>
                                  <TooltipContent side="top" className="max-w-2xl">
                                    {doc.file_path}
                                  </TooltipContent>
                                </Tooltip>
                              )}
                            </TableCell>
                            {/* 第 2 列：文档摘要（截断显示，悬停查看全文） */}
                            <TableCell className="max-w-xs min-w-45 truncate overflow-visible">
                              <Tooltip>
                                <TooltipTrigger asChild>
                                  <div className="truncate">
                                    {doc.content_summary}
                                  </div>
                                </TooltipTrigger>
                                <TooltipContent side="top" className="max-w-2xl">
                                  {doc.content_summary}
                                </TooltipContent>
                              </Tooltip>
                            </TableCell>
                            {/* 第 3 列：文档状态（带颜色 + 详情按钮） */}
                            <TableCell>
                              <div className="flex items-center">
                                {(() => {
                                  const statusDisplay = getStatusDisplay(doc.status)
                                  return (
                                    <span className={statusDisplay.className}>
                                      {t(statusDisplay.labelKey)}
                                    </span>
                                  )
                                })()}

                                {hasDocumentDetails(doc) && <DocumentStatusDetailsDialog doc={doc} />}
                              </div>
                            </TableCell>
                            {/* 第 4 列：文档内容长度 */}
                            <TableCell>{doc.content_length ?? '-'}</TableCell>
                            {/* 第 5 列：分块数量 */}
                            <TableCell>{doc.chunks_count ?? '-'}</TableCell>
                            {/* 第 6 列：创建时间 */}
                            <TableCell className="truncate">
                              {new Date(doc.created_at).toLocaleString()}
                            </TableCell>
                            {/* 第 7 列：更新时间 */}
                            <TableCell className="truncate">
                              {new Date(doc.updated_at).toLocaleString()}
                            </TableCell>
                            {/* 第 8 列：选择复选框 */}
                            <TableCell className="text-center">
                              <Checkbox
                                checked={selectedDocIds.includes(doc.id)}
                                onCheckedChange={(checked) => handleDocumentSelect(doc.id, checked === true)}
                                // disabled={doc.status !== 'processed'}
                                className="mx-auto"
                              />
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TooltipProvider>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </CardContent>
    </Card>
  )
}
