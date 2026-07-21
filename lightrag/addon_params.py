"""
addon_params.py - 可观察附加参数模块

【文件作用】
本模块提供 LightRAG 的附加参数（addon_params）管理功能：
- ObservableAddonParams: 可观察的字典子类，内容变化时自动触发回调
- default_addon_params(): 从环境变量读取默认配置
- normalize_addon_params(): 将用户输入规范化为完整的配置字典

【什么是 addon_params？】
addon_params 是 LightRAG 实例上的自由格式配置字典，
控制摘要语言、实体类型提示词覆盖、分块器参数等。

【什么是“可观察”模式？】
可观察模式是一种设计模式：当数据变化时，自动通知所有“观察者”。
这里，当 addon_params 被修改时，会自动触发回调函数，
让 LightRAG 运行时知道需要刷新缓存的派生状态。
"""

# 启用延迟注解求值
from __future__ import annotations

# 导入类型提示工具：
# - Any: 任意类型
# - Callable: 可调用对象（函数）类型
# - Mapping: 映射类型（类似字典的只读接口）
from typing import Any, Callable, Mapping

# 导入默认摘要语言常量
from lightrag.constants import DEFAULT_SUMMARY_LANGUAGE
# 导入环境变量读取工具和日志记录器
from lightrag.utils import get_env_value, logger


# ==================== 已弃用的参数键 ====================
# 这些键曾经存在于 addon_params 中，但已被每文档的 process_options 取代。
# 当调用者仍然传递它们时，记录一次警告（不中断运行）。
_DEPRECATED_ADDON_PARAM_KEYS: tuple[str, ...] = ("enable_multimodal_pipeline",)
_warned_deprecated_keys: set[str] = set()  # 已经警告过的键（避免重复警告）


def _emit_deprecated_addon_warnings(params: Mapping[str, Any]) -> None:
    """为已弃用的 addon_params 键发出警告（每个键只警告一次）"""
    for key in _DEPRECATED_ADDON_PARAM_KEYS:
        if key in params and key not in _warned_deprecated_keys:
            logger.warning(
                f"addon_params['{key}'] is deprecated and ignored; per-document "
                f"behaviour is now controlled by filename-hint process_options "
                f"(see docs/FileProcessingConfiguration-zh.md)."
            )
            _warned_deprecated_keys.add(key)  # 标记为已警告，下次不再重复


def default_addon_params() -> dict[str, Any]:
    """获取附加参数的默认值（从环境变量读取）

    返回:
        dict: 包含 language、entity_type_prompt_file、chunker 三个默认配置
    """
    # 延迟导入以避免循环依赖（parser_routing → utils → … 循环）
    from lightrag.parser.routing import default_chunker_config

    return {
        # 摘要语言：从环境变量 SUMMARY_LANGUAGE 读取，默认 "English"
        "language": get_env_value("SUMMARY_LANGUAGE", DEFAULT_SUMMARY_LANGUAGE, str),
        # 实体类型提示词文件：从环境变量读取，默认为空（使用内置提示词）
        "entity_type_prompt_file": get_env_value("ENTITY_TYPE_PROMPT_FILE", "", str),
        # 分块器配置：每种分块策略的参数（可在运行时修改，影响后续入队的文档）
        "chunker": default_chunker_config(),
    }


def normalize_addon_params(addon_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """将 addon_params 规范化为带有环境变量默认值的纯字典

    【工作原理】
    1. 如果传入 None，使用全部默认值
    2. 如果传入字典，过滤已弃用的键，然后补充缺失的默认值
    3. 如果传入其他类型，抛出 TypeError

    参数:
        addon_params: 用户提供的附加参数（可以是 None 或字典）

    返回:
        dict: 规范化后的完整配置字典
    """
    from lightrag.parser.routing import default_chunker_config

    if addon_params is None:
        # 未提供参数：使用全部默认值
        normalized = default_addon_params()
    elif isinstance(addon_params, Mapping):
        # 提供了字典：发出弃用警告，过滤弃用键
        _emit_deprecated_addon_warnings(addon_params)
        normalized = {
            k: v
            for k, v in addon_params.items()
            if k not in _DEPRECATED_ADDON_PARAM_KEYS
        }
    else:
        # 类型错误：必须是字典或 None
        raise TypeError(
            f"addon_params must be a Mapping or None, got {type(addon_params).__name__}"
        )

    # 当调用者显式提供 addon_params 时，dataclass 的 default_factory 被跳过，
    # 需要回退到环境变量，确保 ENTITY_TYPE_PROMPT_FILE / SUMMARY_LANGUAGE / chunker 仍然生效。
    normalized.setdefault(
        "language", get_env_value("SUMMARY_LANGUAGE", DEFAULT_SUMMARY_LANGUAGE, str)
    )
    normalized.setdefault(
        "entity_type_prompt_file",
        get_env_value("ENTITY_TYPE_PROMPT_FILE", "", str),
    )
    # 延迟构建分块器默认配置 - 避免损坏的环境变量影响显式提供的 chunker 配置
    if "chunker" not in normalized:
        normalized["chunker"] = default_chunker_config()
    return normalized


# ==================== 可观察附加参数字典 ====================

class ObservableAddonParams(dict[str, Any]):
    """可观察的附加参数字典 - dict 的子类，内容变化时自动触发回调

    【设计模式：观察者模式】
    当字典内容被修改时（添加/删除/更新），
    自动调用 on_change 回调函数，通知 LightRAG 刷新缓存。

    【为什么要继承 dict？】
    继承 dict 让这个类拥有普通字典的所有功能，
    同时通过重写方法（如 __setitem__）添加"变化通知"功能。
    """

    def __init__(
        self,
        *args: Any,
        on_change: Callable[[], None] | None = None,  # 变化回调函数
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)  # 调用父类 dict 的初始化
        self._on_change = on_change  # 保存回调函数

    def _changed(self) -> None:
        """内部方法：触发变化回调"""
        if self._on_change is not None:
            self._on_change()

    def __setitem__(self, key: str, value: Any) -> None:
        """重写设置项操作：params["key"] = value 时触发回调"""
        super().__setitem__(key, value)
        self._changed()

    def __delitem__(self, key: str) -> None:
        """重写删除项操作：del params["key"] 时触发回调"""
        super().__delitem__(key)
        self._changed()

    def clear(self) -> None:
        """重写清空操作：只在字典非空时触发回调"""
        if self:
            super().clear()
            self._changed()

    def pop(self, key: str, default: Any = ...):
        """重写弹出操作：只在键存在时触发回调"""
        existed = key in self
        if default is ...:
            value = super().pop(key)
            self._changed()
        else:
            value = super().pop(key, default)
            if existed:
                self._changed()
        return value

    def popitem(self) -> tuple[str, Any]:
        """重写弹出最后一项操作"""
        item = super().popitem()
        self._changed()
        return item

    def setdefault(self, key: str, default: Any = None) -> Any:
        """重写 setdefault：只在键不存在时触发回调"""
        if key in self:
            return self[key]
        value = super().setdefault(key, default)
        self._changed()
        return value

    def update(self, *args: Any, **kwargs: Any) -> None:
        """重写更新操作：批量更新时触发一次回调"""
        if not args and not kwargs:
            return
        super().update(*args, **kwargs)
        self._changed()

    def __ior__(self, other: Mapping[str, Any]):
        """重写 |= 运算符：params |= {...} 时触发回调"""
        super().__ior__(other)
        self._changed()
        return self
