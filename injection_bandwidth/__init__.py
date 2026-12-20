# -*- coding: utf-8 -*-
"""Minimal reference implementation of the injection-bandwidth correction."""
from .core import (
    correct_host_output,
    h_at_fms,
    highpass_kernel,
    kappa_star,
    lowpass_kernel,
)
from .sensors import SENSOR_GNyq, SEVEN_SENSORS, get_gnvq

__version__ = "1.0.0"

__all__ = [
    "SENSOR_GNyq",
    "SEVEN_SENSORS",
    "correct_host_output",
    "get_gnvq",
    "h_at_fms",
    "highpass_kernel",
    "kappa_star",
    "lowpass_kernel",
]
