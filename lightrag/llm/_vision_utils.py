"""Shared image-input normalization for LLM bindings.

【文件作用】
本文件提供图像输入的“归一化”处理，是所有 LLM 提供商（OpenAI/Gemini/Claude 等）
处理图片输入的共享工具。

【什么是归一化（normalize）？】
用户传入的图片可能有多种格式：纯 base64 字符串、data URL、字典等。
归一化就是将这些不同格式都转换为统一的 NormalizedImage 对象，
方便后面的代码处理。

All LLM bindings accept a unified ``image_inputs`` keyword parameter. Each
element may be:

- a raw base64 string (the MIME type is inferred via ``imghdr`` / magic bytes,
  defaulting to ``image/png``);
- a data URL of the form ``data:<mime>;base64,<payload>``;
- a dict with keys ``base64`` (required) and optional ``mime_type``,
  ``source_id``, ``source_file``, ``modality``, ``doc_id``.

The provider-specific binding code converts the normalized result to its own
content-block format. The VLM pipeline uses :func:`image_cache_metadata` for
cache-key inputs (deliberately excluding ``source_id`` / ``source_file`` so the
same image at different filenames still hits the same entry) and
:func:`image_audit_metadata` for the human-readable ``original_prompt`` audit
block.
"""

# 允许在类型提示中使用尚未完全定义的类型（如 dict[str, Any] 写法）
from __future__ import annotations

import base64   # Base64 编码/解码（图片传输的标准方式）
import hashlib  # 哈希算法库，用于计算 SHA256 标识图片
import re       # 正则表达式，用于匹配 data URL 格式
import struct   # 二进制数据解析，用于从图片文件头中提取宽高
from dataclasses import dataclass  # 数据类装饰器
from pathlib import Path  # 路径操作工具
from typing import Any  # 类型提示

# 正则表达式：匹配 data URL 格式，如 "data:image/png;base64,iVBORw0..."
DATA_URL_RE = re.compile(
    r"^data:(?P<mime>[\w./+-]+);base64,(?P<data>[A-Za-z0-9+/=\s]+)$"
)

# 各种常见图片格式的“魔术字节”（文件开头的固定字节，用于判断图片格式）
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"  # PNG 图片开头标志
_JPEG_SIGNATURE = b"\xff\xd8\xff"       # JPEG 图片开头标志
_GIF_SIGNATURES = (b"GIF87a", b"GIF89a")  # GIF 图片开头标志（两个版本）
_WEBP_RIFF = b"RIFF"  # WebP 容器格式标识
_WEBP_TAG = b"WEBP"   # WebP 标签


# @dataclass(frozen=True): 不可变数据类，创建后不能修改属性
@dataclass(frozen=True)
class NormalizedImage:
    """归一化后的图片数据结构

    【属性说明】
    - index: 图片在列表中的序号
    - raw_bytes: 图片的原始二进制数据
    - mime_type: 图片类型（如 image/png）
    - sha256: 图片内容的哈希值（用于判断是否相同图片，缓存命中）
    - base64_str: 重新编码后的 base64 字符串
    - source_id/source_file: 图片来源标识/文件名
    - modality/doc_id: 模态、文档 ID
    - width/height: 像素宽高（无法解析则为 None）
    """

    index: int          # 图片在列表中的位置（从0开始）
    raw_bytes: bytes    # 原始图片二进制数据
    mime_type: str      # MIME 类型，如 "image/png"
    sha256: str         # 图片内容的 SHA256 哈希值
    base64_str: str     # 干净的 base64 编码字符串
    source_id: str | None    # 图片来源 ID
    source_file: str | None  # 图片来源文件名
    modality: str | None     # 内容模态
    doc_id: str | None       # 关联文档 ID
    # Pixel dimensions parsed from the raster header (None when the format
    # is recognized but dimensions could not be extracted).
    width: int | None = None   # 图片宽度（像素）
    height: int | None = None  # 图片高度（像素）


def _detect_mime(raw: bytes) -> str:
    """根据图片字节开头的“魔术字节”推断 MIME 类型

    参数：raw 图片的原始二进制数据
    返回值：MIME 类型字符串，默认 image/png
    """
    if raw.startswith(_PNG_SIGNATURE):
        return "image/png"
    if raw.startswith(_JPEG_SIGNATURE):
        return "image/jpeg"
    if any(raw.startswith(sig) for sig in _GIF_SIGNATURES):
        return "image/gif"
    if len(raw) >= 12 and raw[0:4] == _WEBP_RIFF and raw[8:12] == _WEBP_TAG:
        return "image/webp"
    return "image/png"  # 无法识别时默认为 png


def _decode_base64(data: str) -> bytes:
    """解码 base64 字符串为二进制数据

    参数：data base64 编码的字符串
    返回值：解码后的二进制数据
    异常：解码失败时抛出 ValueError
    """
    cleaned = re.sub(r"\s+", "", data)  # 去除所有空白字符（换行、空格等）
    try:
        return base64.b64decode(cleaned, validate=True)
    except (base64.binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image data: {exc}") from exc


def _coerce_item(item: Any) -> dict[str, Any]:
    """将单个图片输入项转换为统一字典格式

    【处理三种情况】
    1. 字符串 + data URL 格式 → 提取其中的 base64 和 mime
    2. 普通字符串 → 当作纯 base64
    3. 字典 → 必须包含 'base64' 键

    参数：item 原始输入项（str 或 dict）
    返回值：包含 base64 键的字典
    异常：格式错误时抛出 ValueError 或 TypeError
    """
    if isinstance(item, str):
        match = DATA_URL_RE.match(item.strip())
        if match:
            return {"base64": match.group("data"), "mime_type": match.group("mime")}
        return {"base64": item}
    if isinstance(item, dict):
        if "base64" not in item:
            raise ValueError("image_inputs dict element must contain a 'base64' key")
        return item
    raise TypeError(
        f"image_inputs element must be str or dict, got {type(item).__name__}"
    )


def normalize_image_inputs(
    image_inputs: list[Any] | None,
) -> list[NormalizedImage]:
    """Normalize the unified ``image_inputs`` parameter.

    Returns an empty list when ``image_inputs`` is falsy, so callers can do a
    plain ``if normalized:`` check.

    【处理流程】
    对每个图片输入项：
    1. 转换为字典格式
    2. 解码 base64 为二进制数据
    3. 推断/获取 MIME 类型
    4. 计算 SHA256 哈希
    5. 重新编码为干净的 base64
    6. 解析图片宽高
    7. 汇入为 NormalizedImage 对象

    参数：image_inputs 原始图片输入列表（可为 None）
    返回值：归一化后的 NormalizedImage 列表
    """
    if not image_inputs:  # None 或空列表，返回空列表
        return []

    result: list[NormalizedImage] = []
    for idx, raw_item in enumerate(image_inputs):  # 遍历每个输入项，带上序号
        item = _coerce_item(raw_item)  # 第1步：转换为字典
        raw_bytes = _decode_base64(item["base64"])  # 第2步：解码为二进制
        if not raw_bytes:  # 解码后为空，说明图片无效
            raise ValueError(f"image_inputs[{idx}] decoded to empty bytes")
        # 第3步：优先使用显式指定的 mime_type，没有则自动推断
        mime_type = item.get("mime_type") or _detect_mime(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()  # 第4步：计算哈希
        clean_b64 = base64.b64encode(raw_bytes).decode("ascii")  # 第5步：重新编码
        dims = _dimensions_from_bytes(raw_bytes)  # 第6步：解析宽高
        width, height = (dims[0], dims[1]) if dims else (None, None)
        # 第7步：汇入为 NormalizedImage 对象，加入结果列表
        result.append(
            NormalizedImage(
                index=idx,
                raw_bytes=raw_bytes,
                mime_type=mime_type,
                sha256=sha,
                base64_str=clean_b64,
                source_id=item.get("source_id"),
                source_file=item.get("source_file"),
                modality=item.get("modality"),
                doc_id=item.get("doc_id"),
                width=width,
                height=height,
            )
        )
    return result


def image_cache_metadata(images: list[NormalizedImage]) -> list[dict[str, Any]]:
    """Return cache-key-safe image metadata (no source identifiers).

    Includes ``width`` / ``height`` so the cache key reflects the full
    image digest the design contract specifies (mime, sha256, bytes,
    width, height).  The sha256 alone is sufficient for identity, but
    surfacing dimensions matches the documented audit shape and gives
    diagnostics a one-line "what was sent" without re-decoding.

    【为什么不包含 source_id/source_file？】
    因为相同内容的图片即使文件名不同，也应该命中同一个缓存。

    参数：images 归一化图片列表
    返回值：用于缓存键计算的安全元数据列表
    """
    return [
        {
            "index": img.index,
            "mime_type": img.mime_type,
            "sha256": img.sha256,
            "bytes": len(img.raw_bytes),
            "width": img.width,
            "height": img.height,
        }
        for img in images
    ]


def image_audit_metadata(images: list[NormalizedImage]) -> list[dict[str, Any]]:
    """Return audit metadata suitable for the ``original_prompt`` block.

    Never includes the raw base64 payload — only digests and source pointers.

    【为什么不包含原始 base64？】
    base64 数据很大，容易占用大量日志/存储空间，
    审计信息只需要“让人看得懂发送了什么”而无需完整图片数据。

    参数：images 归一化图片列表
    返回值：包含来源信息的审计元数据列表
    """
    return [
        {
            "index": img.index,
            "mime_type": img.mime_type,
            "sha256": img.sha256,
            "bytes": len(img.raw_bytes),
            "width": img.width,
            "height": img.height,
            "source_id": img.source_id,
            "source_file": img.source_file,
            "modality": img.modality,
            "doc_id": img.doc_id,
        }
        for img in images
    ]


def _read_png_dimensions(data: bytes) -> tuple[int, int] | None:
    """从 PNG 文件头中解析宽高

    【PNG 文件格式知识】
    PNG 的 IHDR【图像头信息块】是第一个数据块，
    宽高信息存在固定偏移位置（无需解码整张图片）。

    参数：data 图片二进制数据（只需要头部）
    返回值：(宽, 高) 元组，无法解析则 None
    """
    # IHDR is the first chunk; width/height are big-endian uint32 at offsets
    # 16/20 (8-byte signature + 4 length + 4 "IHDR" + 4 width + 4 height).
    if len(data) < 24 or not data.startswith(_PNG_SIGNATURE):
        return None
    # 从字节 16-24 解析大端序无符号 32 位整数（宽度、高度）
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _read_gif_dimensions(data: bytes) -> tuple[int, int] | None:
    """从 GIF 文件头中解析宽高

    参数：data 图片二进制数据
    返回值：(宽, 高) 元组，无法解析则 None
    """
    # Logical screen descriptor: width/height are little-endian uint16 at
    # offsets 6/8.
    if len(data) < 10 or not any(data.startswith(sig) for sig in _GIF_SIGNATURES):
        return None
    # 小端序无符号 16 位整数
    width, height = struct.unpack("<HH", data[6:10])
    return width, height


def _read_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """从 JPEG 文件头中解析宽高

    【JPEG 结构】
    JPEG 由多个“标记段”组成，需要依次扫描找到
    SOF（Start-Of-Frame，帧开始）标记，宽高存在其中。

    参数：data 图片二进制数据
    返回值：(宽, 高) 元组，无法解析则 None
    """
    # Scan for a Start-Of-Frame marker (SOF0 / SOF2 / etc.). Skip segments by
    # their length field. We deliberately accept any SOF variant the codec
    # might emit rather than enumerating each one.
    if len(data) < 4 or not data.startswith(_JPEG_SIGNATURE):
        return None
    i = 2
    n = len(data)
    while i < n:  # 循环扫描每个标记段
        if data[i] != 0xFF:
            return None
        # Skip fill bytes.
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            return None
        marker = data[i]  # 当前标记字节
        i += 1
        # Standalone markers without a length field.
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            return None
        segment_len = struct.unpack(">H", data[i : i + 2])[0]  # 段长度
        if segment_len < 2 or i + segment_len > n:
            return None
        # SOF0..SOF15 except 0xC4 (DHT), 0xC8 (JPG reserved), 0xCC (DAC).
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            # SOF payload: precision(1) + height(2) + width(2) + …
            if i + 7 > n:
                return None
            # 注意 JPEG 中高度在前，宽度在后
            height, width = struct.unpack(">HH", data[i + 3 : i + 7])
            return width, height
        i += segment_len  # 跳过当前段，继续扫描下一个标记
    return None


def _read_webp_dimensions(data: bytes) -> tuple[int, int] | None:
    """从 WebP 文件头中解析宽高

    【WebP 有三种子格式】
    VP8（有损）、VP8L（无损）、VP8X（扩展，支持动画/透明度等）
    三种格式的宽高存储位置和方式不同，需分别处理。

    参数：data 图片二进制数据
    返回值：(宽, 高) 元组，无法解析则 None
    """
    if len(data) < 30 or data[0:4] != _WEBP_RIFF or data[8:12] != _WEBP_TAG:
        return None
    chunk_type = data[12:16]  # 数据块类型标识
    if chunk_type == b"VP8 ":
        # Lossy: 3-byte tag + 3-byte sync code at offset 23, then 4 bytes
        # holding 14-bit width / 14-bit height in little-endian halves.
        if len(data) < 30:
            return None
        width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return width, height
    if chunk_type == b"VP8L":
        # Lossless: signature(0x2F) + 4 bytes encoding 14-bit width-1 / 14-bit
        # height-1 starting at offset 21.
        if len(data) < 25 or data[20] != 0x2F:
            return None
        b0, b1, b2, b3 = data[21], data[22], data[23], data[24]
        width = ((b1 & 0x3F) << 8 | b0) + 1
        height = ((b3 & 0x0F) << 10 | b2 << 2 | (b1 & 0xC0) >> 6) + 1
        return width, height
    if chunk_type == b"VP8X":
        # Extended: 3 bytes width-1 / 3 bytes height-1, little-endian, at
        # offsets 24/27.
        if len(data) < 30:
            return None
        width = (data[24] | data[25] << 8 | data[26] << 16) + 1
        height = (data[27] | data[28] << 8 | data[29] << 16) + 1
        return width, height
    return None  # 未知子格式


def read_image_dimensions(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` for a raster image, or ``None`` if unknown.

    Reads only the file header — no Pillow dependency. Supports PNG, JPEG,
    GIF and WebP (VP8 / VP8L / VP8X). Returns ``None`` for unsupported
    formats and on any I/O or parse error so callers can fall back to a
    skipped/failure decision without raising.

    【为什么不用 Pillow 库？】
    Pillow 是一个很大的图像处理库，只为了获取宽高引入它代价太大。
    本函数只需读取文件头部前 64KB 就能获取宽高。

    参数：path 图片文件路径
    返回值：(宽, 高) 元组，无法解析则 None
    """
    try:
        with open(path, "rb") as fh:
            header = fh.read(64 * 1024)  # 只读前 64KB（图片头信息通常很小）
    except OSError:  # 文件不存在或读取失败
        return None
    return _dimensions_from_bytes(header)


def _dimensions_from_bytes(data: bytes) -> tuple[int, int] | None:
    """Run the four header readers against a byte buffer.

    Shared between the file-path entry point (:func:`read_image_dimensions`)
    and :func:`normalize_image_inputs`, which receives raster payloads
    decoded from the unified ``image_inputs`` parameter.

    【工作方式】
    依次尝试 PNG、GIF、JPEG、WebP 四种解析器，
    哪个能成功解析就用那个的结果。

    参数：data 图片字节数据
    返回值：(宽, 高) 元组，无法解析则 None
    """
    if not data:
        return None
    for reader in (
        _read_png_dimensions,
        _read_gif_dimensions,
        _read_jpeg_dimensions,
        _read_webp_dimensions,
    ):
        try:
            dims = reader(data)
        except (struct.error, IndexError, ValueError):  # 解析失败，尝试下一个格式
            continue
        if dims:
            return dims
    return None  # 四种格式都无法解析
