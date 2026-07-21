"""
passwords.py - 密码哈希和验证工具

【文件作用】
本文件提供密码的哈希和验证功能，用于用户认证。

【什么是密码哈希？】
密码不能明文存储（不安全），需要转换为"哈希值"。
哈希是单向的：可以从密码计算哈希，但不能从哈希反推密码。
登录时，将用户输入的密码哈希后与存储的哈希对比。

【什么是 bcrypt？】
bcrypt 是一种安全的密码哈希算法，
它故意设计得很慢，防止暴力破解。
"""

# 导入 bcrypt - 密码哈希库
import bcrypt

# bcrypt 密码前缀（用于识别存储的密码格式）
BCRYPT_PASSWORD_PREFIX = "{bcrypt}"


def hash_password(password: str) -> str:
    """将明文密码转换为 AUTH_ACCOUNTS 可用的 bcrypt 哈希值

    参数:
        password: 明文密码

    返回:
        str: 带前缀的 bcrypt 哈希字符串
    """
    salt = bcrypt.gensalt()  # 生成随机盐值（增加安全性）
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")  # 计算哈希
    return f"{BCRYPT_PASSWORD_PREFIX}{hashed}"  # 添加前缀并返回


def verify_password(plain_password: str, stored_password: str) -> bool:
    """验证明文密码是否与存储的密码匹配

    参数:
        plain_password: 用户输入的明文密码
        stored_password: 存储的密码规范（可能带 {bcrypt} 前缀）

    返回:
        bool: 密码是否匹配
    """
    if stored_password.startswith(BCRYPT_PASSWORD_PREFIX):
        hashed_password = stored_password[len(BCRYPT_PASSWORD_PREFIX) :]
        if not hashed_password:
            return False
        try:
            return bcrypt.checkpw(
                plain_password.encode("utf-8"), hashed_password.encode("utf-8")
            )
        except ValueError:
            return False

    return stored_password == plain_password
