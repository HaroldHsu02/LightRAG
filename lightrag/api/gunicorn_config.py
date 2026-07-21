# gunicorn_config.py
"""Gunicorn 服务器配置文件

【文件作用】
本文件是 Gunicorn 的配置文件，定义了如何启动、日志、关闭 LightRAG 服务。

【什么是 Gunicorn？】
Gunicorn 是 Python 的 WSGI/ASGI 服务器，支持处理很多并发请求。
它可以启动多个“worker进程”，提高服务器的并发处理能力。
LightRAG 使用 Gunicorn + Uvicorn Worker 来运行异步 FastAPI 应用。

【本文件定义了什么？】
1. 日志配置（日志文件位置、轮换大小、处理器）
2. 生命周期钩子函数（on_starting/on_exit/post_fork）
【什么是钩子函数？】
钩子函数是在特定时机自动被调用的函数。
例如 on_starting 会在 Gunicorn 启动时自动执行。
"""
import os        # 操作系统接口（环境变量、进程 ID）
import logging   # Python 标准日志库
from lightrag.kg.shared_storage import finalize_share_data  # 释放共享存储资源
from lightrag.utils import setup_logger, get_env_value  # 日志设置、读取环境变量
from lightrag.constants import (
    DEFAULT_LOG_MAX_BYTES,     # 日志文件默认最大字节数
    DEFAULT_LOG_BACKUP_COUNT,  # 默认保留的日志备份数量
    DEFAULT_LOG_FILENAME,      # 默认日志文件名
)


# 从环境变量获取日志目录路径，未设置则使用当前工作目录
log_dir = os.getenv("LOG_DIR", os.getcwd())
# 拼接完整的日志文件路径
log_file_path = os.path.abspath(os.path.join(log_dir, DEFAULT_LOG_FILENAME))

# 确保日志目录存在，不存在则创建（exist_ok=True 表示已存在不报错）
os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

# 从环境变量获取日志文件最大大小和备份数量
log_max_bytes = get_env_value("LOG_MAX_BYTES", DEFAULT_LOG_MAX_BYTES, int)
log_backup_count = get_env_value("LOG_BACKUP_COUNT", DEFAULT_LOG_BACKUP_COUNT, int)

# 以下变量会由 run_with_gunicorn.py 在启动时设置
# 这里先声明为 None，等待外部赋值
workers = None    # worker 进程数量
bind = None       # 监听地址（如 0.0.0.0:9621）
loglevel = None   # 日志级别
certfile = None   # SSL 证书文件
keyfile = None    # SSL 密钥文件

# 开启 preload_app：主进程预先加载应用，再 fork 出 worker 进程
# 好处：节省内存（共享代码段）、启动更快
preload_app = True

# 使用 Uvicorn Worker 来处理异步 ASGI 应用（FastAPI 需要异步支持）
worker_class = "uvicorn.workers.UvicornWorker"

# 其他 Gunicorn 配置

# ==================== 日志配置 ====================
# 错误日志和访问日志都默认写入同一个文件
errorlog = os.getenv("ERROR_LOG", log_file_path)  # 默认写入 lightrag.log
accesslog = os.getenv("ACCESS_LOG", log_file_path)  # 默认写入 lightrag.log

# 日志详细配置字典（Python logging 标准配置格式）
logconfig_dict = {
    "version": 1,  # 配置格式版本（固定为1）
    "disable_existing_loggers": False,  # 不禁用已存在的日志器
    # 日志格式化器：定义日志输出的文字格式
    "formatters": {
        "standard": {"format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"},
    },
    # 日志处理器：定义日志输出到哪里
    "handlers": {
        "console": {  # 控制台输出
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "stream": "ext://sys.stdout",
        },
        "file": {  # 文件输出（带自动轮换）
            "class": "logging.handlers.RotatingFileHandler",  # 轮换日志：文件过大时自动切换新文件
            "formatter": "standard",
            "filename": log_file_path,
            "maxBytes": log_max_bytes,      # 单个日志文件最大字节数
            "backupCount": log_backup_count, # 保留备份文件数量
            "encoding": "utf8",
        },
    },
    # 日志过滤器：可以过滤掉不需要的日志行
    "filters": {
        "path_filter": {
            "()": "lightrag.utils.LightragPathFilter",  # 自定义过滤器（过滤健康检查等噪音请求）
        },
    },
    # 日志器：为不同模块配置不同的处理方式
    "loggers": {
        "lightrag": {  # LightRAG 自己的日志
            "handlers": ["console", "file"],
            "level": loglevel.upper() if loglevel else "INFO",
            "propagate": False,  # 不向上传播（避免重复输出）
        },
        "gunicorn": {  # Gunicorn 本身的日志
            "handlers": ["console", "file"],
            "level": loglevel.upper() if loglevel else "INFO",
            "propagate": False,
        },
        "gunicorn.error": {  # Gunicorn 错误日志
            "handlers": ["console", "file"],
            "level": loglevel.upper() if loglevel else "INFO",
            "propagate": False,
        },
        "gunicorn.access": {  # Gunicorn 访问日志（每个请求的记录）
            "handlers": ["console", "file"],
            "level": loglevel.upper() if loglevel else "INFO",
            "propagate": False,
            "filters": ["path_filter"],  # 应用路径过滤器，过滤掉健康检查等噪音
        },
    },
}


def on_starting(server):
    """Gunicorn 启动时的钩子函数

    在 fork 出第一个 worker 进程之前执行。
    可以在这里为所有进程做额外的初始化工作。

    参数：
        server: Gunicorn 服务器实例
    """
    print("=" * 80)
    print(f"GUNICORN MASTER PROCESS: on_starting jobs for {workers} worker(s)")
    print(f"Process ID: {os.getpid()}")  # 当前进程 ID
    print("=" * 80)

    # 内存使用情况监控（可选，需要 psutil 库）
    try:
        import psutil  # 第三方系统信息库

        process = psutil.Process(os.getpid())  # 获取当前进程对象
        memory_info = process.memory_info()  # 获取内存信息
        msg = (
            f"Memory usage after initialization: {memory_info.rss / 1024 / 1024:.2f} MB"
        )
        print(msg)
    except ImportError:  # psutil 未安装，跳过监控
        print("psutil not installed, skipping memory usage reporting")

    # 打印日志文件位置，方便用户查看
    print(f"LightRAG log file: {log_file_path}\n")

    print("Gunicorn initialization complete, forking workers...\n")


def on_exit(server):
    """Gunicorn 关闭时的钩子函数

    在这里释放共享资源是个好时机。

    参数：
        server: Gunicorn 服务器实例
    """
    print("=" * 80)
    print("GUNICORN MASTER PROCESS: Shutting down")
    print(f"Process ID: {os.getpid()}")

    print("Finalizing shared storage...")
    finalize_share_data()  # 释放多进程共享内存、金锦锁等资源

    print("Gunicorn shutdown complete")
    print("=" * 80)


def post_fork(server, worker):
    """worker 进程 fork 出来后的钩子函数

    【什么是 fork？】
    fork 是创建子进程的方式，主进程“分裂”出子进程。
    每个 worker 进程都需要重新设置自己的日志器。

    参数：
        server: Gunicorn 服务器实例
        worker: 当前 worker 进程实例
    """
    # 设置主要日志器
    log_level = loglevel.upper() if loglevel else "INFO"
    setup_logger("uvicorn", log_level, add_filter=False, log_file_path=log_file_path)
    setup_logger(
        "uvicorn.access", log_level, add_filter=True, log_file_path=log_file_path
    )
    setup_logger("lightrag", log_level, add_filter=True, log_file_path=log_file_path)

    # 设置所有 lightrag 子模块的日志器（遍历已注册的所有日志器名称）
    for name in logging.root.manager.loggerDict:
        if name.startswith("lightrag."):
            setup_logger(name, log_level, add_filter=True, log_file_path=log_file_path)

    # 禁用 uvicorn.error 日志器（避免重复输出错误信息）
    uvicorn_error_logger = logging.getLogger("uvicorn.error")
    uvicorn_error_logger.handlers = []  # 清空处理器
    uvicorn_error_logger.setLevel(logging.CRITICAL)  # 只记录致命错误
    uvicorn_error_logger.propagate = False  # 不向上传播
