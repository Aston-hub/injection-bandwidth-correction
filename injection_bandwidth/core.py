# -*- coding: utf-8 -*-
"""Kernel construction and post-hoc injection-bandwidth correction.

This module implements the operator used in the manuscript:

    kappa_b* = GNyq_b + 0.44 ,                        (criterion)
    F_corr_b = F_up_b + HP_b * (F_b - F_up_b - mean(F_b - F_up_b))
               + mean(F_b - F_up_b) .

The low-pass kernel is a 41-tap Kaiser-windowed Gaussian MTF kernel.  The
operator only needs a host output, the low-resolution MS image, and the
sensor GNyq values; it does not need access to the host implementation and
does not use the PAN image.
"""
from __future__ import annotations

from typing import Dict, List, Tuple, Union

import cv2
import numpy as np

from .sensors import get_gnvq


# ---------------------------------------------------------------------------
# Filter construction (kept numerically equivalent to the benchmark code)
# ---------------------------------------------------------------------------

def _fspecial_gauss(size: Tuple[int, int], sigma: float) -> np.ndarray:
    """2-D Gaussian window, equivalent to MATLAB fspecial('gaussian')."""
    m, n = [(ss - 1.0) / 2.0 for ss in size]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    total = h.sum()
    if total != 0.0:
        h /= total
    return h


def _fir_filter_wind(hd: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Windowed FIR construction used by the MTF low-pass kernel."""
    hd = np.rot90(np.fft.fftshift(np.rot90(hd, 2)), 2)
    h = np.fft.fftshift(np.fft.ifft2(hd))
    h = np.rot90(h, 2)
    h = h * window
    h = np.clip(h, a_min=0.0, a_max=np.max(h))
    h = h / np.sum(h)
    return h


def kappa_star(gnyq: float) -> float:
    """Closed-form criterion bandwidth kappa* = GNyq + 0.44."""
    return float(gnyq) + 0.44


def lowpass_kernel(
    gnyq: float, ratio: float, kappa: float, taps: int = 41
) -> np.ndarray:
    """Return the 41-tap Kaiser-windowed Gaussian MTF low-pass kernel."""
    if taps % 2 != 1:
        raise ValueError("taps must be odd")
    n = int(taps)
    fcut = 1.0 / (float(ratio) * float(kappa))
    alpha = np.sqrt(
        ((n - 1) * (fcut / 2.0)) ** 2 / (-2.0 * np.log(float(gnyq)))
    )
    h = _fspecial_gauss((n, n), float(alpha))
    hd = h / np.max(h)
    window = np.kaiser(n, 0.5)
    return np.real(_fir_filter_wind(hd, window)).astype(np.float64)


def highpass_kernel(
    gnyq: float, ratio: float, kappa: float, taps: int = 41
) -> np.ndarray:
    """Return HP = delta - LP, where LP is the criterion low-pass kernel."""
    lp = lowpass_kernel(gnyq, ratio, kappa, taps=taps)
    hp = -lp.copy()
    hp[taps // 2, taps // 2] += 1.0
    return hp


def _kernel_response_at(lp: np.ndarray, frequency: float, nfft: int = 8192) -> float:
    """1-D frequency response of the symmetric kernel along its central row.

    This is the convention used for the H_b(f_MS) checks in the manuscript:
    take the central horizontal profile of the 2-D kernel, normalize its DC
    gain to one, and evaluate its DTFT at f_MS = 1/(2r).
    """
    center_row = np.asarray(lp[lp.shape[0] // 2, :], dtype=np.float64).copy()
    center_row /= center_row.sum()
    profile = np.zeros(int(nfft), dtype=np.float64)
    start = (int(nfft) - center_row.size) // 2
    profile[start : start + center_row.size] = center_row
    response = np.abs(np.fft.fftshift(np.fft.fft(profile)))
    freqs = np.fft.fftshift(np.fft.fftfreq(int(nfft)))
    return float(np.interp(float(frequency), freqs, response))


def h_at_fms(
    gnyq: float, ratio: float, kappa: float, taps: int = 41
) -> float:
    """Measured low-pass response at f_MS for one band configuration."""
    lp = lowpass_kernel(gnyq, ratio, kappa, taps=taps)
    return _kernel_response_at(lp, 0.5 / float(ratio))


# ---------------------------------------------------------------------------
# Correction operator
# ---------------------------------------------------------------------------

def _as_hwc_float(array: np.ndarray) -> np.ndarray:
    a = np.asarray(array, dtype=np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3:
        raise ValueError(f"Expected a 2-D or 3-D array, got shape {a.shape}")
    return a


def _kappas(sensor: str, kappa: Union[str, float], channels: int) -> List[float]:
    gn_ms, _ = get_gnvq(sensor)
    if channels > gn_ms.size:
        raise ValueError(
            f"Sensor {sensor} provides {gn_ms.size} band GNyq values, "
            f"but the host output has {channels} bands"
        )
    if isinstance(kappa, str):
        if kappa.lower() != "criterion":
            raise ValueError("kappa must be 'criterion' or a number")
        return [kappa_star(gn_ms[b]) for b in range(channels)]
    return [float(kappa)] * channels


def correct_host_output(
    host: np.ndarray,
    ms_lr: np.ndarray,
    sensor: str,
    ratio: int = 4,
    kappa: Union[str, float] = "criterion",
    taps: int = 41,
    return_info: bool = False,
):
    """Band-limit the increment of a host output to the MS-measured band.

    Parameters
    ----------
    host : (H, W, C) array
        Full-resolution host output, normalized to [0, 1].
    ms_lr : (H/r, W/r, C) array
        Low-resolution MS image, normalized to [0, 1].
    sensor : str
        Sensor name understood by :mod:`injection_bandwidth.sensors`.
    ratio : int
        Spatial scale ratio r (default 4).
    kappa : "criterion" or float
        "criterion" uses kappa_b* = GNyq_b + 0.44 band-wise.  A float uses
        the same kappa for every band (kappa=1.0 reproduces the standard
        MTF-matched kernel).
    taps : int
        Kernel length (odd; default 41).
    return_info : bool
        If true, return (corrected, info), where info contains the kappa
        values and the measured H(f_MS) of the correction kernels.

    Returns
    -------
    corrected : np.ndarray
        Float32 array with the same shape as ``host``, clipped to [0, 1].
    """
    host = _as_hwc_float(host)
    ms_lr = _as_hwc_float(ms_lr)
    ratio = int(ratio)

    if host.shape[:2] != (ms_lr.shape[0] * ratio, ms_lr.shape[1] * ratio):
        raise ValueError(
            "host and ms_lr spatial sizes are not related by the requested "
            f"ratio: host={host.shape[:2]}, ms_lr={ms_lr.shape[:2]}, ratio={ratio}"
        )
    if host.shape[2] != ms_lr.shape[2]:
        raise ValueError("host and ms_lr must have the same number of bands")

    channels = host.shape[2]
    kappas = _kappas(sensor, kappa, channels)

    # Bicubic upsampling of the low-resolution MS image; this is the same
    # interpolation used in the manuscript's experiments.
    up = cv2.resize(
        ms_lr,
        (host.shape[1], host.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32)

    residual = host.astype(np.float32) - up
    dc = np.mean(residual, axis=(0, 1), keepdims=True)

    hp_kernels = []
    lp_kernels = []
    for b in range(channels):
        gn_ms, _ = get_gnvq(sensor)
        lp = lowpass_kernel(gn_ms[b], ratio, kappas[b], taps=taps)
        hp = -lp.copy()
        hp[taps // 2, taps // 2] += 1.0
        lp_kernels.append(lp)
        hp_kernels.append(hp)

    corrected = np.empty_like(host, dtype=np.float32)
    for b in range(channels):
        # cv2.filter2D performs correlation; rotate by 180 degrees to obtain
        # convolution.  BORDER_REPLICATE matches the benchmark implementation.
        filtered = cv2.filter2D(
            np.asarray(residual[..., b] - dc[0, 0, b], dtype=np.float32),
            -1,
            np.rot90(np.asarray(hp_kernels[b], dtype=np.float32), 2),
            borderType=cv2.BORDER_REPLICATE,
        )
        corrected[..., b] = up[..., b] + filtered + dc[0, 0, b]
    corrected = np.clip(corrected, 0.0, 1.0).astype(np.float32)

    if not return_info:
        return corrected

    h_values = [
        _kernel_response_at(lp_kernels[b], 0.5 / float(ratio))
        for b in range(channels)
    ]
    info: Dict[str, object] = {
        "sensor": sensor,
        "ratio": ratio,
        "taps": taps,
        "kappa_mode": kappa,
        "kappa_values": [float(v) for v in kappas],
        "h_at_fms": h_values,
        "proxy_share_at_fms": [1.0 - h for h in h_values],
    }
    return corrected, info
