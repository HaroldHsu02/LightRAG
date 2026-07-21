"""
lightrag/__init__.py - LightRAG 包的入口文件

【文件作用】
这是 LightRAG Python 包的初始化文件。
当用户执行 `from lightrag import LightRAG` 时，
Python 会先执行这个文件。

【什么是 __init__.py？】
__init__.py 是 Python 包的入口文件，
它告诉 Python 这个目录是一个包（package），
并定义从包中导入时可用的名称。

【延迟加载（Lazy Loading）】
本文件使用延迟加载策略：
只有在真正需要时才导入 LightRAG 类，
这样可以加快 `import lightrag` 的速度。
"""

# 导入类型提示工具
# TYPE_CHECKING: 仅在类型检查时为 True，运行时为 False
from typing import TYPE_CHECKING, Any

# 导入版本号
from ._version import __version__ as __version__

# 定义包的公开 API（from lightrag import * 时导出的名称）
__all__ = [
    "LightRAG",       # 主类 - RAG 框架的核心
    "QueryParam",     # 查询参数数据类
    "RoleLLMConfig",  # 角色 LLM 配置
    "RoleSpec",       # 角色规格
    "ROLES",          # 角色注册表
    "__version__",    # 版本号
]

# 类型检查时的导入（仅用于 IDE 和 mypy，运行时不执行）
if TYPE_CHECKING:
    from .lightrag import (
        LightRAG as LightRAG,
        QueryParam as QueryParam,
        ROLES as ROLES,
        RoleLLMConfig as RoleLLMConfig,
        RoleSpec as RoleSpec,
    )


# 需要延迟加载的名称集合
_LAZY_EXPORTS = {"LightRAG", "QueryParam", "RoleLLMConfig", "RoleSpec", "ROLES"}


def __getattr__(name: str) -> Any:
    """模块级别的 __getattr__ - 实现延迟加载

    【工作原理】
    当用户访问 lightrag.LightRAG 时，
    Python 会先在这个文件中查找，找不到就调用 __getattr__。
    这时才真正导入 LightRAG 类。
    """
    if name in _LAZY_EXPORTS:
        from .lightrag import LightRAG, QueryParam, RoleLLMConfig, RoleSpec, ROLES

        values = {
            "LightRAG": LightRAG,
            "QueryParam": QueryParam,
            "RoleLLMConfig": RoleLLMConfig,
            "RoleSpec": RoleSpec,
            "ROLES": ROLES,
        }
        value = values[name]
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__author__ = "Zirui Guo"
__url__ = "https://github.com/HKUDS/LightRAG"
