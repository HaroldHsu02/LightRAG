"""
file_atomic.py - 原子文件写入工具

【文件作用】
本文件提供安全的原子文件写入功能。

【什么是原子写入？】
原子写入确保文件要么完整写入，要么完全不写入，
不会出现"写了一半"的损坏文件。
就像原子操作一样，不可分割。

【工作原理】
1. 先写入临时文件（.tmp.<pid>.<tid>.<ns>）
2. 写入完成后，用 os.replace 原子性地重命名为目标文件
3. 在 POSIX 和 Windows 上都是原子操作

【为什么放在包根目录？】
因为 lightrag.utils 和 lightrag/kg/* 都需要它，
放在 kg/ 下会导致循环导入。
本模块仅依赖标准库，避免依赖问题。

- A Python exception (``write_fn`` raised, ``os.replace`` failed, etc.):
  ``finally`` runs, the in-flight tmp is removed best-effort, and the
  exception propagates. The on-disk destination is the prior snapshot.
- A process-level kill (SIGKILL, OOM, hard reboot) between writing the tmp
  and the rename: ``finally`` does not run, the tmp survives as an orphan,
  and ``reap_orphan_tmp_files`` cleans it on the next startup once it ages
  past the threshold.

What is *not* preserved across the inode swap done by ``os.replace``: owner,
group, ACLs, xattrs, hard-link relationships, and any symlink-target identity.
The mode bits (rwx) are preserved explicitly - see ``_preserve_mode``.
"""

from __future__ import annotations

import glob
import logging
import os
import stat
import threading
import time
from typing import Callable

logger = logging.getLogger("lightrag")

# Orphan .tmp files older than this are reaped on startup. Large enough that
# an in-flight write from another live process cannot plausibly still be
# running (multi-million-node graphml writes finish in minutes, not hours).
TMP_REAP_AGE_SECONDS = 3600


def tmp_path_for(file_name: str) -> str:
    """Return a per-writer tmp sibling for ``file_name``.

    The suffix embeds PID, thread id, and a nanosecond timestamp so that
    multiple concurrent writers - separate processes sharing the same working
    directory, or multiple threads inside one process - cannot trample each
    other's in-flight tmp and leave a "no such file" rename error behind.
    """
    return f"{file_name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"


def _preserve_mode(tmp: str, dst: str, workspace: str) -> None:
    """Carry ``dst``'s existing mode bits onto ``tmp`` before the rename.

    Without this, ``os.replace`` swaps the inode and the new file inherits
    umask defaults — any intentional restriction (e.g. chmod 0600) on the
    prior snapshot would be silently widened.
    """
    if not os.path.exists(dst):
        return
    try:
        os.chmod(tmp, stat.S_IMODE(os.stat(dst).st_mode))
    except OSError as exc:
        logger.warning(f"[{workspace}] Could not preserve mode of {dst}: {exc}")


def reap_orphan_tmp_files(
    file_name: str,
    workspace: str = "_",
    age_seconds: int = TMP_REAP_AGE_SECONDS,
    extra_patterns: tuple[str, ...] = (),
) -> None:
    """Delete stale tmp siblings of ``file_name`` left behind by hard kills.

    Default pattern matches ``glob.escape(file_name) + ".tmp.*"`` - the suffix
    shape produced by ``tmp_path_for``. ``extra_patterns`` accepts already-built
    glob patterns and is intended for migrating away from legacy naming
    schemes (e.g. Faiss's previous fixed ``<meta>.tmp`` suffix, which the
    default pattern's trailing ``.*`` will not match).

    ``glob.escape`` is required because ``file_name`` is composed from
    ``working_dir + namespace`` and can legitimately contain glob
    metacharacters (workspace ``[v2]``, ``*``, ``?``). Concatenating naively
    would silently miss the real orphan or widen the match to tmp files of
    unrelated storage types.
    """
    patterns = [glob.escape(file_name) + ".tmp.*", *extra_patterns]
    now = time.time()
    for pattern in patterns:
        for path in glob.glob(pattern):
            try:
                age = now - os.path.getmtime(path)
            except OSError:
                continue
            if age < age_seconds:
                continue
            try:
                os.remove(path)
                logger.info(
                    f"[{workspace}] Reaped orphan tmp file: {path} (age {age:.0f}s)"
                )
            except OSError as exc:
                logger.warning(
                    f"[{workspace}] Failed to reap orphan tmp file {path}: {exc}"
                )


def atomic_write(
    file_name: str,
    write_fn: Callable[[str], None],
    workspace: str = "_",
) -> None:
    """Run ``write_fn(tmp_path)`` then atomically replace ``file_name`` with it.

    ``write_fn`` is responsible for actually producing the file contents at
    the path it receives. It must not assume the tmp path equals ``file_name``
    - Faiss/Nano callers rely on the tmp path being a real sibling.

    On any exception from ``write_fn`` or from the rename, the tmp is removed
    best-effort and the exception propagates. The destination file is not
    touched in that case.
    """
    tmp = tmp_path_for(file_name)
    try:
        write_fn(tmp)
        _preserve_mode(tmp, file_name, workspace)
        os.replace(tmp, file_name)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError as exc:
            logger.warning(
                f"[{workspace}] Failed to remove tmp after failed atomic write: {exc}"
            )
        raise
