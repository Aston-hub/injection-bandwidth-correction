# -*- coding: utf-8 -*-
"""Small array I/O helpers.

The preferred input format is a float ``.npy`` array in [0, 1] with shape
(H, W, C).  ``.npz`` files with a named key and multi-band TIFF/PNG files are
also accepted.  Integer images are scaled by their dtype maximum.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np


def to_float01(array: np.ndarray) -> np.ndarray:
    """Convert an image-like array to float32 in approximately [0, 1]."""
    a = np.asarray(array)
    if a.dtype.kind in ("u", "i"):
        info = np.iinfo(a.dtype)
        return (a.astype(np.float32) / float(info.max)).astype(np.float32)
    if a.dtype.kind == "b":
        return a.astype(np.float32)
    out = a.astype(np.float32)
    if out.size and (out.min() < -1e-4 or out.max() > 1.0001):
        warnings.warn(
            "Float input is outside [0, 1]. The correction expects normalized "
            "reflectance and will clip the result to [0, 1].",
            RuntimeWarning,
            stacklevel=2,
        )
    return out


def load_array(path: str, key: Optional[str] = None) -> np.ndarray:
    """Load an array from .npy, .npz, .tif/.tiff, or a raster image."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(p, allow_pickle=False) as data:
            if key is None:
                if len(data.files) != 1:
                    raise ValueError(
                        f"{p} has multiple arrays; pass the key explicitly"
                    )
                key = data.files[0]
            arr = data[key]
    elif suffix in (".tif", ".tiff"):
        try:
            import tifffile
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install tifffile to read TIFF files") from exc
        arr = tifffile.imread(str(p))
    else:
        raise ValueError(
            f"Unsupported file type {suffix!r}. Use .npy, .npz, or .tif/.tiff."
        )
    return to_float01(arr)


def save_json(path: str, data: dict) -> None:
    """Write a small JSON metadata file (no external dependencies)."""
    import json

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
