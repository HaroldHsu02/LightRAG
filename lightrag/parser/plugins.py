"""第三方解析引擎发现（``lightrag.parsers`` 入口点）。

【文件作用】
LightRAG 允许第三方包通过"入口点"（entry point）机制
注册自己的解析引擎。这个文件负责发现并运行这些插件。

第三方包通过在 ``lightrag.parsers`` 组中声明一个入口点来暴露解析引擎::

    # 第三方包的 pyproject.toml
    [project.entry-points."lightrag.parsers"]
    myengine = "my_pkg.lightrag_plugin:register"

【什么是入口点（entry point）？】
入口点是 Python 包的一种"插件插口"机制。
第三方包安装后，会在自己的元数据里登记一个"我能提供某某功能"，
主程序通过 importlib.metadata 就能发现并加载它，
无需修改主程序代码。

每个入口点必须解析为一个**无参数可调用对象**（函数），
由它自己调用 :func:`lightrag.parser.registry.register_parser` 完成注册。
这个可调用对象应该"导入开销小"：把解析器实现的导入推迟到
``ParserSpec.impl`` 字符串里（注册表已经会延迟加载它）。

:func:`load_third_party_parsers` 在每个进程中被调用一次，
由两个驱动解析器的入口调用——API 服务器（``create_app``，
在路由规则验证之前，这样 ``LIGHTRAG_PARSER`` 就能引用第三方引擎名）
和调试 CLI（``lightrag.parser.cli.main``，在构建 ``--engine`` 选项之前）。
直接嵌入 LightRAG 的库用户可以自己在构建管道前调用它。

完整的插件编写指南见 ``docs/ThirdPartyParser-zh.md``。
"""

# 支持新式类型注解语法
from __future__ import annotations

# logging：Python 标准日志库，用于记录插件加载信息/错误
import logging
# entry_points：从已安装包的元数据中发现入口点
from importlib.metadata import entry_points

# 插件登记的入口点组名（第三方包要把插件登记在这个组下）
ENTRY_POINT_GROUP = "lightrag.parsers"

# 创建名为 "lightrag" 的日志记录器
logger = logging.getLogger("lightrag")

# 模块级标志：记录是否已经加载过插件（用于幂等控制）
_loaded = False


def load_third_party_parsers(*, force: bool = False) -> list[str]:
    """发现并运行所有 ``lightrag.parsers`` 入口点。

    【什么是幂等（idempotent）？】
    幂等指"执行一次和执行多次效果相同"。
    这个函数默认只会在一个进程里真正加载一次，
    重复调用会直接返回，避免插件被重复注册。

    每进程幂等（``force=True`` 可强制重新运行，供测试使用）。
    返回成功加载的入口点名称列表。某个插件加载失败时，
    会记录其来源并跳过——一个坏掉的第三方包不应该拖垮
    服务器启动或调试 CLI；内置引擎是静态注册的，永远不会受影响。

    参数:
        force: 是否强制重新加载（默认 False，测试用）

    返回:
        list[str]: 成功加载的插件名称列表
    """
    global _loaded  # 声明要修改模块级的 _loaded 标志
    if _loaded and not force:  # 已加载过且未强制重新加载
        return []  # 直接返回空列表，不重复加载
    _loaded = True  # 标记为已加载

    loaded: list[str] = []  # 收集成功加载的插件名
    # 遍历所有登记在 lightrag.parsers 组下的入口点
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            register = ep.load()  # 加载入口点指向的注册函数
            register()  # 调用它，完成插件自注册
        except Exception as e:  # 某个插件加载出错
            # 记录错误日志（包含插件名、来源、异常信息）后跳过
            logger.error(
                "[parser-plugins] failed to load parser plugin %r (%s): %s",
                ep.name,
                ep.value,
                e,
            )
            continue  # 跳过这个坏插件，继续加载其他的
        loaded.append(ep.name)  # 记录成功加载的插件名
        # 记录一条信息日志，表示插件加载成功
        logger.info("[parser-plugins] loaded parser plugin %r (%s)", ep.name, ep.value)
    return loaded  # 返回所有成功加载的插件名
