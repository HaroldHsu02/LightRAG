"""任何已注册解析器引擎的统一 sidecar 调试 CLI

【文件作用】
这是一个命令行工具，用于单独调试某个解析器。
它把一个源文件通过解析器注册表调度
（get_parser(engine).parse(...)），并把生成的 sidecar（以及
外部引擎的原始包）写入扁平布局——没有 __parsed__/ 中间层，
源文件从不被归档——这样产物可以在输入文件旁边被检查。
因为调度走注册表，通过 register_parser 注册的第三方引擎
是有效的 --engine 选择，无需修改 CLI。

【什么是 CLI？】
CLI = Command Line Interface（命令行界面），就是在终端里
通过输入命令来使用的工具，不像图形界面那样点击按钮。

【调用方式】::

    python -m lightrag.parser.cli path/to/sample.docx --engine native
    python -m lightrag.parser.cli path/to/sample.pdf  --engine mineru
    python -m lightrag.parser.cli path/to/sample.pdf  --engine docling --force-reparse

完整参考见 docs/ParserDebugCLI-zh.md。
"""

# 支持新式类型注解语法
from __future__ import annotations

import argparse   # 命令行参数解析
import asyncio    # 异步编程（运行异步解析器）
import json       # JSON 读写（解析 sidecar 文件）
import sys        # 系统接口（退出码、标准错误）
from contextlib import ExitStack  # 上下文管理器栈（管理多个补丁）
from pathlib import Path          # 跨平台路径操作
from typing import Any            # 类型提示
from unittest import mock         # 测试模拟（用于打补丁）


def _normalize_direct_script_sys_path() -> None:
    """规范化直接运行脚本时的 sys.path

    【作用】
    当用户直接用 "python lightrag/parser/cli.py" 运行（而不是
    "python -m lightrag.parser.cli"）时，Python 会把 lightrag/parser
    加到 sys.path，这会让原生解析器的第三方 docx 导入错误地
    解析到 parser/docx。这个函数修正 sys.path 避免这个问题。

    【什么是 sys.path？】
    sys.path 是 Python 查找模块的目录列表。导入一个模块时，
    Python 会按顺序在这些目录里查找。
    """
    if __package__:
        return  # 作为模块导入时不需要处理

    parser_dir = Path(__file__).resolve().parent  # parser 目录
    repo_root = parser_dir.parent.parent          # 仓库根目录

    # 直接执行会把 lightrag/parser 加到 sys.path，这会让
    # 原生解析器的第三方 docx 导入解析到 parser/docx。
    # 移除 parser 目录，把仓库根目录放到最前。
    sys.path[:] = [
        entry for entry in sys.path if Path(entry or ".").resolve() != parser_dir
    ]
    repo_root_str = str(repo_root)
    if repo_root_str in sys.path:
        sys.path.remove(repo_root_str)
    sys.path.insert(0, repo_root_str)  # 仓库根目录置顶


# 模块加载时立即执行路径规范化
_normalize_direct_script_sys_path()


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器

    【作用】
    定义这个 CLI 接受哪些命令行参数（如 --engine、--preview）。

    【设计考虑】
    注册表导入按设计是廉价的（不会拉入解析器实现），所以
    在这里派生 --engine 选项让第三方引擎可选，而不会让
    --help 为重量级导入付出代价。

    返回:
        argparse.ArgumentParser: 配置好的参数解析器
    """
    from lightrag.parser.registry import supported_parser_engines

    engines = sorted(supported_parser_engines())  # 获取所有支持的引擎

    parser = argparse.ArgumentParser(
        prog="parse_sidecar",
        description=(
            "Run a registered parser engine on a single file and emit sidecar "
            "artifacts (plus a raw bundle for external engines) into a flat "
            "layout alongside the source. No __parsed__/ middle layer; the "
            "source file is never moved."
        ),
    )
    # 位置参数：要解析的源文件
    parser.add_argument("input_file", type=Path, help="Source file to parse.")
    # --engine：选择解析引擎（必选）
    parser.add_argument(
        "--engine",
        required=True,
        choices=engines,  # 只能从支持的引擎中选
        help="Parser engine to drive.",
    )
    # -o/--sidecar-parent-dir：输出父目录
    parser.add_argument(
        "-o",
        "--sidecar-parent-dir",
        type=Path,
        default=None,
        help=(
            "Parent directory for <name>.parsed/ and <name>.<engine>_raw/. "
            "Default: the source file's parent directory."
        ),
    )
    # --doc-id：覆盖文档 ID
    parser.add_argument(
        "--doc-id",
        default=None,
        help="Override the doc id. Default: doc-<md5(absolute input path)>.",
    )
    # --force-reparse：强制重新解析（仅外部引擎）
    parser.add_argument(
        "--force-reparse",
        action="store_true",  # 布尔标志，出现即为 True
        help=(
            "Only affects mineru/docling. By default a non-empty raw_dir is "
            "treated as a valid cache and reused without manifest checks; "
            "this flag clears raw_dir and forces a fresh download/parse."
        ),
    )
    # --preview：预览的行数
    parser.add_argument(
        "--preview",
        type=int,
        default=5,
        metavar="N",
        help="Number of block rows to preview after parsing (0 disables).",
    )
    return parser


def _print_summary(blocks_path: Path, raw_dir: Path | None, preview: int) -> None:
    """打印 sidecar 解析结果的摘要

    【作用】
    读取生成的 blocks 文件（sidecar），打印文档名、doc_id、
    引擎、块数等元数据，并预览前几个内容块。

    参数:
        blocks_path: blocks 文件路径
        raw_dir: 原始包目录（外部引擎才有）
        preview: 预览的块数（0 禁用）
    """
    # 读取 blocks 文件（第一行是元数据，其余是块行）
    with blocks_path.open("r", encoding="utf-8") as fh:
        meta_line = fh.readline().strip()  # 第一行：元数据
        if not meta_line:
            raise SystemExit(f"empty blocks file at {blocks_path}")
        meta = json.loads(meta_line)  # 解析元数据 JSON
        rows = [json.loads(line) for line in fh if line.strip()]  # 解析块行
    parsed_dir = blocks_path.parent
    # 打印各项元数据
    print(f"parsed dir : {parsed_dir} (exists={parsed_dir.exists()})")
    if raw_dir is not None:
        print(f"raw dir    : {raw_dir} (exists={raw_dir.exists()})")
    print(f"document   : {meta.get('document_name')}")
    print(f"doc_id     : {meta.get('doc_id')}")
    print(f"engine     : {meta.get('parse_engine')}")
    print(f"blocks     : {meta.get('blocks')}")
    print(
        f"sidecars   : tables={meta.get('table_file')} "
        f"drawings={meta.get('drawing_file')} "
        f"equations={meta.get('equation_file')} "
        f"asset_dir={meta.get('asset_dir')}"
    )
    # 预览前 N 个块
    if preview > 0 and rows:
        shown = min(preview, len(rows))
        print(f"--- preview (first {shown} of {len(rows)} blocks) ---")
        for row in rows[:preview]:
            heading = row.get("heading") or ""
            content = (row.get("content") or "").replace("\n", " ")
            # 截断过长内容为 80 字符
            snippet = content if len(content) <= 80 else content[:77] + "..."
            print(f"  [{row.get('blockid', '')[:8]}] heading={heading!r} :: {snippet}")


def _print_raw_summary(result: dict, preview: int) -> None:
    """打印无 sidecar 引擎的摘要（legacy / 任何非 sidecar 第三方引擎）

    【作用】
    有些引擎（如 legacy）不生成 sidecar 文件，只返回纯文本内容。
    这个函数打印那些结果的摘要。

    参数:
        result: 解析结果字典
        preview: 预览的字符数（0 禁用）
    """
    content = result.get("content") or ""  # 提取的纯文本
    print(f"engine     : {result.get('parse_engine')}")
    print(f"format     : {result.get('parse_format')}")
    print(f"content    : {len(content)} chars")
    # 预览前 400 字符
    if preview > 0 and content:
        snippet = content[:400]
        print(f"--- preview (first {len(snippet)} of {len(content)} chars) ---")
        print(snippet + ("..." if len(content) > len(snippet) else ""))


async def _run(args: argparse.Namespace) -> int:
    """异步执行解析任务（CLI 的核心逻辑）

    【作用】
    根据命令行参数，调用选定的解析器解析一个文件，
    并打印结果摘要。返回退出码（0=成功，1=失败）。

    【设计考虑】
    管道 + 重量级解析器导入被延迟，这样 --help 和
    输入文件存在性检查不需要为它们付出代价。

    参数:
        args: 解析后的命令行参数

    返回:
        int: 退出码（0 成功，1 失败）
    """
    # 延迟导入重量级模块
    from lightrag.constants import FULL_DOCS_FORMAT_PENDING_PARSE
    from lightrag.parser.base import ParseContext
    from lightrag.parser.external._base import ExternalParserBase
    from lightrag.parser.registry import get_parser, suffix_capabilities
    from lightrag.parser.debug import build_debug_rag
    from lightrag.parser.docx.parse_document import DocxContentError
    from lightrag.utils import compute_mdhash_id
    import lightrag.pipeline as pipeline_mod
    import lightrag.utils_pipeline as utils_pipeline_mod

    # 解析源文件路径并检查存在
    source = args.input_file.resolve()
    if not source.is_file():
        print(f"error: input file does not exist: {source}", file=sys.stderr)
        return 1

    # 提前拒绝后缀/引擎不匹配：否则管道会在 IR 构建器
    # 深处失败，错误消息不够友好。
    suffix = source.suffix.lstrip(".").lower()
    supported = suffix_capabilities(args.engine)
    if suffix not in supported:
        print(
            f"error: engine '{args.engine}' does not support .{suffix or '<no suffix>'} "
            f"files (supported: {', '.join(sorted(supported))})",
            file=sys.stderr,
        )
        return 1

    # 获取解析器实例
    parser = get_parser(args.engine)
    if parser is None:
        print(f"error: engine '{args.engine}' is not registered", file=sys.stderr)
        return 1
    is_external = isinstance(parser, ExternalParserBase)  # 是否外部引擎

    # 准备输出目录
    sidecar_parent = (args.sidecar_parent_dir or source.parent).resolve()
    sidecar_parent.mkdir(parents=True, exist_ok=True)

    parsed_dir = sidecar_parent / f"{source.name}.parsed"  # sidecar 输出目录
    # 外部引擎在 sidecar 旁边保留一个原始包；其名字从
    # 引擎自己的 raw_dir_suffix 派生（镜像扁平化的
    # raw_dir_for_parsed_dir 布局），所以任何外部引擎都能在这里工作。
    raw_dir = (
        sidecar_parent / f"{source.name}{parser.raw_dir_suffix}"
        if is_external
        else None
    )

    # 计算文档 ID（默认用路径的 md5）
    doc_id = args.doc_id or compute_mdhash_id(str(source), prefix="doc-")

    def _patched_artifact_dir(
        file_path: str | None = None,
        *,
        parent_hint: Any | None = None,
    ) -> Path:
        """补丁：把生产布局扁平化为调试布局

        把生产的 "<INPUT_DIR>/__parsed__/<base>.parsed/" 布局
        扁平化为 "<sidecar_parent>/<source.name>.parsed/"，这样
        sidecar 和源文件并排放置。
        """
        return parsed_dir

    def _lenient_bundle(
        raw_dir_arg: Path, _source_file: Path | None = None, *_args: Any, **_kwargs: Any
    ) -> bool:
        """宽松的缓存检查：原始目录非空即视为有效缓存

        容忍 ExternalParserBase 钩子的仅关键字 engine_params
        （以及任何未来参数）——这个桩替换 is_bundle_valid。
        """
        return raw_dir_arg.exists() and any(raw_dir_arg.iterdir())

    def _force_miss(*_args: Any, **_kwargs: Any) -> bool:
        """强制未命中：总是返回 False（忽略缓存，重新解析）"""
        return False

    # 根据 --force-reparse 选择缓存检查策略
    bundle_check = _force_miss if args.force_reparse else _lenient_bundle

    async def _noop_archive(*_args: Any, **_kwargs: Any) -> None:
        """空操作归档：不移动源文件（调试时保留原文件）"""
        return None

    rag = build_debug_rag()  # 构建调试用的 LightRAG 替身

    # ExitStack 管理多个 mock 补丁的生命周期
    with ExitStack() as stack:
        # 补丁 1：重定向 sidecar 输出到扁平布局。
        # parsed_artifact_dir_for 在模块加载时被 from-import 到
        # pipeline，所以两个命名空间都要打补丁。
        stack.enter_context(
            mock.patch.object(
                utils_pipeline_mod,
                "parsed_artifact_dir_for",
                _patched_artifact_dir,
            )
        )
        stack.enter_context(
            mock.patch.object(
                pipeline_mod,
                "parsed_artifact_dir_for",
                _patched_artifact_dir,
            )
        )

        # 补丁 2：原始缓存策略。ExternalParserBase.parse 调用
        # self.is_bundle_valid(...)，所以直接补丁解析后的实例
        # 方法——无需知道其模块就能用于任何外部引擎。
        if is_external:
            stack.enter_context(
                mock.patch.object(parser, "is_bundle_valid", bundle_check)
            )

        # 补丁 3：保持源文件不动。每个引擎通过
        # ctx.archive_source -> lightrag.pipeline.archive_docx_source_after_... 归档
        stack.enter_context(
            mock.patch.object(
                pipeline_mod,
                "archive_docx_source_after_full_docs_sync",
                _noop_archive,
            )
        )

        try:
            # 调用解析器解析文件
            result = (
                await parser.parse(
                    ParseContext(
                        rag,
                        doc_id,
                        str(source),
                        {
                            "parse_format": FULL_DOCS_FORMAT_PENDING_PARSE,
                            "content": "",
                        },
                    )
                )
            ).to_dict()  # 转为字典
        except DocxContentError as exc:
            # 原生 DOCX 解析器现在在内容限制违反时抛出异常
            # （而不是 sys.exit），这样服务器管道可以只让违规
            # 文档失败。保持友好的 CLI 体验：打印格式化消息
            # 并返回非零退出码，不打印堆栈跟踪。
            print(str(exc), file=sys.stderr)
            return 1

    # 根据是否有 sidecar 打印不同摘要
    blocks_path = result.get("blocks_path") or ""
    if blocks_path:
        _print_summary(Path(blocks_path), raw_dir, args.preview)
    else:
        # 无 sidecar（legacy / 非 sidecar 第三方引擎）：结果
        # 携带纯文本，所以摘要它而不是 blocks 文件。
        _print_raw_summary(result, args.preview)
    return 0  # 成功


def main(argv: list[str] | None = None) -> int:
    """CLI 入口函数

    【作用】
    程序的主入口：加载第三方解析器插件，解析命令行参数，
    然后运行异步解析任务。

    参数:
        argv: 命令行参数列表（None 则用 sys.argv）

    返回:
        int: 退出码
    """
    # 在构建 --engine 选项之前发现第三方解析器引擎，
    # 这样 `lightrag.parsers` 入口点引擎在这里可选，
    # 与服务器中完全一样（服务器在 create_app 中加载插件）。
    from lightrag.parser.plugins import load_third_party_parsers

    load_third_party_parsers()  # 加载第三方插件
    args = _build_parser().parse_args(argv)  # 解析命令行参数
    return asyncio.run(_run(args))  # 运行异步任务


# 脚本直接运行时的入口点
if __name__ == "__main__":
    sys.exit(main())
