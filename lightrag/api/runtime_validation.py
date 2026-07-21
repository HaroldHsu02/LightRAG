"""运行时环境验证模块

【文件作用】
本文件在服务器启动时验证运行环境配置是否正确。
例如：.env 中配置了 LIGHTRAG_RUNTIME_TARGET=host，
但实际运行在 Docker 容器中，就会报错提醒用户。

【什么是容器运行时？】
- host（宿主机）：程序直接运行在你的电脑/服务器上
- Docker：程序运行在隔离的容器中
- Kubernetes：程序运行在 K8s 集群的 Pod 中

【主要功能】
1. detect_runtime_environment() - 检测当前运行环境
2. validate_runtime_target() - 验证配置与实际环境是否匹配
3. validate_runtime_target_from_env_file() - 从 .env 文件读取并验证
"""

# 允许在类型提示中使用尚未定义的类名（Python 3.7+ 兼容）
from __future__ import annotations

import os  # 操作系统接口，用于读取环境变量
from dataclasses import dataclass  # 数据类装饰器，简化类定义
from pathlib import Path  # 路径操作工具（比字符串拼接更安全）

from dotenv import dotenv_values  # 读取 .env 文件中的键值对

# 被视为"容器运行时"的目标值集合
# 如果 .env 中 LIGHTRAG_RUNTIME_TARGET 是这些值之一，表示期望运行在容器中
_CONTAINER_RUNTIME_TARGETS = {"compose", "docker"}


# @dataclass 装饰器：自动生成 __init__、__repr__ 等方法
# frozen=True 表示创建后不可修改（类似常量）
@dataclass(frozen=True)
class RuntimeEnvironment:
    """运行环境描述类 - 记录当前进程的运行位置

    【属性说明】
    - in_container: 是否在容器中（Docker 或 Kubernetes 都算）
    - in_docker: 是否在 Docker/Podman 容器中
    - in_kubernetes: 是否在 Kubernetes 集群中
    """

    in_container: bool  # 是否在容器内（Docker 或 K8s）
    in_docker: bool  # 是否在 Docker 容器内
    in_kubernetes: bool  # 是否在 Kubernetes Pod 内

    # @property 装饰器：让方法像属性一样访问（调用时不需要括号）
    @property
    def label(self) -> str:
        """返回运行环境的可读标签（用于错误消息显示）"""
        if self.in_kubernetes:  # 优先检查 K8s
            return "Kubernetes"
        if self.in_docker:  # 其次检查 Docker
            return "Docker"
        return "host"  # 都不是则为宿主机


def _read_cgroup_content() -> str:
    """读取 cgroup 文件内容（用于检测容器环境）

    【什么是 cgroup？】
    cgroup（Control Groups）是 Linux 内核特性，
    Docker/K8s 用它来隔离容器进程。
    通过读取 /proc/1/cgroup 文件内容可以判断是否在容器中。

    返回值：cgroup 文件内容字符串，读取失败返回空字符串
    """
    # 尝试两个可能的 cgroup 文件路径
    for candidate in ("/proc/1/cgroup", "/proc/self/cgroup"):
        try:
            return Path(candidate).read_text(encoding="utf-8")
        except OSError:  # 文件不存在或无权限（Windows 上必然失败）
            continue
    return ""  # 都读取失败，返回空字符串


def detect_runtime_environment(
    environ: dict[str, str] | None = None,
) -> RuntimeEnvironment:
    """检测当前进程的运行环境（宿主机 / Docker / Kubernetes）

    【检测原理】
    通过多种信号综合判断：
    - 环境变量（KUBERNETES_SERVICE_HOST 只在 K8s 中存在）
    - 特征文件（/.dockerenv 只在 Docker 容器中存在）
    - cgroup 内容（包含 docker/kubepods 等关键词）

    参数：
        environ: 环境变量字典，默认使用 os.environ
    返回值：
        RuntimeEnvironment 对象，描述当前运行位置
    """
    environ = environ or os.environ  # 如果没传入，使用系统环境变量
    cgroup_content = _read_cgroup_content().lower()  # 读取 cgroup 并转小写

    # 判断是否在 Kubernetes 中（满足任一条件即可）
    in_kubernetes = bool(
        environ.get("KUBERNETES_SERVICE_HOST")  # K8s 自动注入的环境变量
        or Path("/var/run/secrets/kubernetes.io/serviceaccount").exists()  # K8s 服务账户文件
        or "kubepods" in cgroup_content  # cgroup 中包含 kubepods
        or "kubernetes" in cgroup_content  # cgroup 中包含 kubernetes
    )
    # 判断是否在 Docker/Podman 容器中
    in_docker = bool(
        Path("/.dockerenv").exists()  # Docker 特有的标记文件
        or Path("/run/.containerenv").exists()  # Podman 特有的标记文件
        or any(
            marker in cgroup_content
            for marker in ("docker", "containerd", "libpod", "podman")
        )  # cgroup 中包含容器运行时关键词
    )

    # 构建并返回运行环境描述对象
    return RuntimeEnvironment(
        in_container=in_kubernetes or in_docker,  # 在 K8s 或 Docker 中都算容器
        in_docker=in_docker,
        in_kubernetes=in_kubernetes,
    )


def load_runtime_target_from_env_file(env_path: str | Path = ".env") -> str | None:
    """从 .env 文件中读取 LIGHTRAG_RUNTIME_TARGET 的值

    参数：
        env_path: .env 文件路径，默认为当前目录下的 .env
    返回值：
        目标字符串（如 "host"、"docker"），未配置则返回 None
    """
    env_values = dotenv_values(str(env_path))  # 解析 .env 文件为字典
    runtime_target = env_values.get("LIGHTRAG_RUNTIME_TARGET")  # 获取目标配置
    if runtime_target is None:  # 没有配置该变量
        return None
    return runtime_target.strip()  # 去除首尾空格后返回


def validate_runtime_target(
    runtime_target: str | None,
    runtime_environment: RuntimeEnvironment | None = None,
) -> tuple[bool, str | None]:
    """验证 .env 中的运行时目标是否与实际环境匹配

    【验证逻辑】
    - 目标是 "host" → 实际必须在宿主机上
    - 目标是 "docker"/"compose" → 实际必须在容器中
    - 其他值 → 无效配置

    参数：
        runtime_target: .env 中配置的目标值
        runtime_environment: 实际运行环境（默认自动检测）
    返回值：
        元组 (是否通过, 错误消息)。通过时错误消息为 None
    """
    # 没有配置目标 → 无需验证，直接通过
    if runtime_target is None:
        return True, None

    normalized_target = runtime_target.strip().lower()  # 标准化：去空格、转小写
    runtime_environment = runtime_environment or detect_runtime_environment()  # 自动检测环境

    # 情况1：目标要求宿主机运行
    if normalized_target == "host":
        if runtime_environment.in_container:  # 但实际在容器中 → 冲突！
            return (
                False,
                "Configuration error in .env: LIGHTRAG_RUNTIME_TARGET=host.\n"
                "This value from .env requires the server process to run on the host, "
                f"but the current process is running inside {runtime_environment.label}.",
            )
        return True, None  # 确实在宿主机上，通过

    # 情况2：目标要求容器运行（docker 或 compose）
    if normalized_target in _CONTAINER_RUNTIME_TARGETS:
        if runtime_environment.in_container:  # 确实在容器中，通过
            return True, None
        return (  # 实际在宿主机上 → 冲突！
            False,
            f"Configuration error in .env: LIGHTRAG_RUNTIME_TARGET={runtime_target}.\n"
            "This value from .env requires the server process to run inside Docker or "
            "Kubernetes, but the current process is running on the host.",
        )

    # 情况3：无效的目标值
    return (
        False,
        f"Configuration error in .env: LIGHTRAG_RUNTIME_TARGET={runtime_target!r}.\n"
        "This value from .env must be 'host' or 'compose' (alias: 'docker').",
    )


def validate_runtime_target_from_env_file(
    env_path: str | Path = ".env",
    runtime_environment: RuntimeEnvironment | None = None,
) -> tuple[bool, str | None]:
    """便捷函数：从 .env 文件读取目标并验证

    这是上面两个函数的组合：
    1. load_runtime_target_from_env_file() 读取配置
    2. validate_runtime_target() 验证配置

    参数：
        env_path: .env 文件路径
        runtime_environment: 实际运行环境（默认自动检测）
    返回值：
        元组 (是否通过, 错误消息)
    """
    runtime_target = load_runtime_target_from_env_file(env_path)  # 步骤1：读取
    return validate_runtime_target(runtime_target, runtime_environment)  # 步骤2：验证
