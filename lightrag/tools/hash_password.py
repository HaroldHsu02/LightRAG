"""LightRAG 密码哈希工具

【文件作用】
本文件是一个命令行工具，用于生成 bcrypt 密码哈希值。
生成的哈希值用于配置 .env 文件中的 AUTH_ACCOUNTS 参数。

【使用场景】
当你需要为 LightRAG API 服务器配置用户认证时，
需要将密码转换为哈希值（不能明文存储密码）。

【使用方法】
    # 交互式输入密码（推荐，密码不会显示在屏幕上）
    python -m lightrag.tools.hash_password

    # 直接指定密码
    python -m lightrag.tools.hash_password mypassword

    # 带用户名（输出可直接粘贴到 AUTH_ACCOUNTS）
    python -m lightrag.tools.hash_password --username admin mypassword
    # 输出: admin:$2b$12$xxxxx...
"""

import argparse  # 命令行参数解析库
import getpass   # 安全密码输入（输入时不显示字符）

# 导入密码哈希函数（使用 bcrypt 算法）
from lightrag.api.passwords import hash_password


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器

    【什么是 argparse？】
    argparse 是 Python 标准库，用于解析命令行参数。
    例如: python hash_password.py --username admin mypass
    其中 --username 是可选参数，mypass 是位置参数。

    返回值：配置好的参数解析器对象
    """
    parser = argparse.ArgumentParser(
        description="Generate a bcrypt password value for AUTH_ACCOUNTS."
    )
    # 位置参数：密码（可选，不提供则交互式输入）
    parser.add_argument(
        "password",
        nargs="?",  # "?" 表示这个参数可有可无
        help="Password to hash. If omitted, a secure prompt is used.",
    )
    # 可选参数：用户名
    parser.add_argument(
        "--username",
        help="Optional username. When provided, output is ready to paste into AUTH_ACCOUNTS.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """主函数 - 工具入口点

    参数：
        argv: 命令行参数列表（默认从 sys.argv 读取）
    返回值：
        退出码，0 表示成功
    """
    parser = build_parser()  # 创建参数解析器
    args = parser.parse_args(argv)  # 解析命令行参数
    # 如果命令行没提供密码，使用安全输入方式（输入时不显示）
    password = args.password or getpass.getpass("Password: ")
    if not password:  # 密码不能为空
        parser.error("password cannot be empty")

    # 调用 bcrypt 哈希函数将明文密码转换为哈希值
    hashed_password = hash_password(password)
    if args.username:  # 如果提供了用户名
        # 输出格式: "username:hash"，可直接粘贴到 AUTH_ACCOUNTS
        print(f"{args.username}:{hashed_password}")
    else:  # 没有用户名，只输出哈希值
        print(hashed_password)
    return 0  # 返回 0 表示成功


# 当直接运行本文件时执行 main()
# 例如: python -m lightrag.tools.hash_password
if __name__ == "__main__":
    raise SystemExit(main())
