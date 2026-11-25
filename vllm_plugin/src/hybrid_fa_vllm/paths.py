"""Where the project sources live.  `hybrid_attn/` and `kernels/nv/` are not packaged: they are imported from the
project tree (HYBRID_FA_ROOT, default: the directory that holds vllm_plugin/, which is right for an editable
install), the model loader from FLASHNEXT_DIR."""
from __future__ import annotations

import os
import sys


def project_root() -> str:
    root = os.environ.get("HYBRID_FA_ROOT")
    if not root:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    if not os.path.isdir(os.path.join(root, "hybrid_attn")):
        raise RuntimeError(
            f"hybrid_attn/ not found under {root!r}: set HYBRID_FA_ROOT to the hybrid_fa project directory")
    return root


def kernel_dir() -> str:
    return os.environ.get("HFA_KERNEL_DIR") or os.path.join(project_root(), "kernels", "nv")


def add_project_to_path() -> str:
    root = project_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def add_flashnext_to_path() -> str:
    d = os.environ.get("FLASHNEXT_DIR")
    if not d:
        raise RuntimeError("FLASHNEXT_DIR is not set (directory that holds flashnext/loader.py)")
    d = os.path.expanduser(d)
    if not os.path.isfile(os.path.join(d, "flashnext", "loader.py")):
        raise RuntimeError(f"flashnext/loader.py not found under FLASHNEXT_DIR={d!r}")
    if d not in sys.path:
        sys.path.insert(0, d)
    return d
