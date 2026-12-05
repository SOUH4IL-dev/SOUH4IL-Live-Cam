"""Runtime bootstrap for optional native acceleration libraries."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_DLL_HANDLES: list[object] = []
_BOOTSTRAPPED = False


def bootstrap_native_runtime() -> None:
    """Expose pip-installed NVIDIA DLLs without hard-coded machine paths."""

    global _BOOTSTRAPPED
    if _BOOTSTRAPPED or sys.platform != "win32":
        return

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    candidates: list[Path] = []
    nvidia_root = site_packages / "nvidia"
    if nvidia_root.is_dir():
        for package in sorted(nvidia_root.iterdir()):
            for folder_name in ("bin", "lib"):
                folder = package / folder_name
                if folder.is_dir():
                    candidates.append(folder)
    torch_lib = site_packages / "torch" / "lib"
    if torch_lib.is_dir():
        candidates.append(torch_lib)

    for directory in candidates:
        directory_text = str(directory)
        os.environ["PATH"] = directory_text + os.pathsep + os.environ.get("PATH", "")
        try:
            _DLL_HANDLES.append(os.add_dll_directory(directory_text))
        except (AttributeError, OSError):
            continue

    import onnxruntime as ort

    ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
    _BOOTSTRAPPED = True
