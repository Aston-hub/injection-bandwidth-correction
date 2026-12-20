#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the correction on a deterministic synthetic example.

The example is for checking the API and visualizing the operation; it is
not a benchmark and makes no claim about the quality of a particular host.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from injection_bandwidth import correct_host_output


def make_synthetic_scene(size: int = 256, ratio: int = 4):
    """Return (pan, ms_lr, gt) with HWC arrays in [0, 1]."""
    height = width = int(size)
    low_h = low_w = int(size // ratio)
    yy, xx = np.mgrid[0:height, 0:width]

    # Coarse land-cover-like regions plus fine texture.
    field = (((xx // 64) + (yy // 64)) % 2).astype(np.float32)
    roof = ((xx > 140) & (xx < 212) & (yy > 38) & (yy < 112)).astype(np.float32)
    water = ((((xx - 70.0) / 1.0) ** 2 + ((yy - 190.0) / 1.0) ** 2) < 36.0**2).astype(
        np.float32
    )
    texture = 0.03 * np.sin(2.0 * np.pi * xx / 9.0) * np.cos(
        2.0 * np.pi * yy / 11.0
    )
    fine = 0.04 * np.sin(2.0 * np.pi * xx / 5.2) * np.sin(
        2.0 * np.pi * yy / 6.4
    )

    base = np.array([0.28, 0.36, 0.42, 0.52], dtype=np.float32)
    gt = np.empty((height, width, 4), dtype=np.float32)
    band_weight = [0.8, 1.0, 1.2, 0.7]
    for b in range(4):
        gt[..., b] = (
            base[b]
            + 0.16 * field
            + 0.14 * roof
            - 0.06 * water
            + band_weight[b] * texture
            + (1.0 if b < 3 else 0.4) * fine
        )
    gt = np.clip(gt, 0.0, 1.0).astype(np.float32)

    # A panchromatic proxy: spectral mixture plus high-frequency content.
    pan = (
        0.25 * gt[..., 0]
        + 0.35 * gt[..., 1]
        + 0.25 * gt[..., 2]
        + 0.15 * gt[..., 3]
        + 0.04 * np.sin(2.0 * np.pi * xx / 4.7) * np.cos(2.0 * np.pi * yy / 5.1)
    )
    pan = np.clip(pan, 0.0, 1.0).astype(np.float32)

    ms_lr = cv2.resize(gt, (low_w, low_h), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    return pan, ms_lr, gt


def make_toy_host(pan: np.ndarray, ms_lr: np.ndarray, ratio: int) -> np.ndarray:
    """A simple intensity-plus-detail host; for demonstration only."""
    height, width = pan.shape
    up = cv2.resize(ms_lr, (width, height), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )
    intensity = up.mean(axis=2)
    intensity_lr = ms_lr.mean(axis=2)
    pan_lr = cv2.resize(pan, (ms_lr.shape[1], ms_lr.shape[0]), interpolation=cv2.INTER_AREA)
    gain = float(np.std(intensity_lr) / (np.std(pan_lr) + 1e-8))
    bias = float(np.mean(intensity_lr) - gain * np.mean(pan_lr))
    pan_matched = gain * pan + bias
    host = up + (pan_matched - intensity)[..., None]
    return np.clip(host, 0.0, 1.0).astype(np.float32)


def save_rgb_preview(path: Path, image: np.ndarray) -> None:
    rgb = np.clip(image[..., :3], 0.0, 1.0)
    bgr = (rgb[..., ::-1] * 255.0).round().astype(np.uint8)
    cv2.imwrite(str(path), bgr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensor", default="GF-2")
    ap.add_argument("--ratio", type=int, default=4)
    ap.add_argument("--outdir", default=str(Path(__file__).parent / "demo_output"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pan, ms_lr, gt = make_synthetic_scene(ratio=args.ratio)
    host = make_toy_host(pan, ms_lr, args.ratio)
    corrected, info = correct_host_output(
        host, ms_lr, args.sensor, ratio=args.ratio, return_info=True
    )

    np.save(outdir / "pan.npy", pan)
    np.save(outdir / "ms_lr.npy", ms_lr)
    np.save(outdir / "host.npy", host)
    np.save(outdir / "corrected.npy", corrected)
    np.save(outdir / "gt_for_demo_only.npy", gt)
    save_rgb_preview(outdir / "host_rgb.png", host)
    save_rgb_preview(outdir / "corrected_rgb.png", corrected)
    save_rgb_preview(outdir / "ms_lr_rgb.png", ms_lr)

    info = dict(info)
    info["mean_abs_change"] = float(np.mean(np.abs(corrected - host)))
    info["max_abs_change"] = float(np.max(np.abs(corrected - host)))
    info["note"] = "Synthetic demo only; not a performance benchmark."
    with open(outdir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print("sensor:", args.sensor)
    print("host/ms shapes:", host.shape, ms_lr.shape)
    print("kappa values:", [round(v, 4) for v in info["kappa_values"]])
    print("H(f_MS) per band:", [round(v, 6) for v in info["h_at_fms"]])
    print("mean |correction|:", f"{info['mean_abs_change']:.6f}")
    print("wrote:", outdir)


if __name__ == "__main__":
    main()
