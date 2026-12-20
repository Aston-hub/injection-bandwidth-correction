# -*- coding: utf-8 -*-
"""Sensor MTF parameters used by the correction.

Band order is R, G, B, NIR.  Values follow the sensor table used in the
manuscript.  GF-1 and GF-2 share the same PMS-like GNyq values.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

SENSOR_GNyq: Dict[str, Dict[str, object]] = {
    # Chinese high-resolution / Jilin series (R, G, B, NIR)
    "GF1": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    "GF-1": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    "GF2": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    "GF-2": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    "JL1": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    "Jilin1": {"MS": (0.26, 0.24, 0.22, 0.22), "PAN": 0.16},
    # International sensors used in the analytic check
    "QB": {"MS": (0.30, 0.32, 0.34, 0.22), "PAN": 0.15},
    "QuickBird": {"MS": (0.30, 0.32, 0.34, 0.22), "PAN": 0.15},
    "WV2": {"MS": (0.35, 0.35, 0.35, 0.27), "PAN": 0.11},
    "WV-2": {"MS": (0.35, 0.35, 0.35, 0.27), "PAN": 0.11},
    "WV3": {"MS": (0.35, 0.36, 0.36, 0.35), "PAN": 0.16},
    "WV-3": {"MS": (0.35, 0.36, 0.36, 0.35), "PAN": 0.16},
    "IKONOS": {"MS": (0.29, 0.28, 0.26, 0.28), "PAN": 0.17},
    "GeoEye1": {"MS": (0.23, 0.23, 0.23, 0.23), "PAN": 0.16},
    "GeoEye-1": {"MS": (0.23, 0.23, 0.23, 0.23), "PAN": 0.16},
}

# The seven sensor configurations used for the 7 x 4 x 3 analytic check.
SEVEN_SENSORS: Tuple[str, ...] = (
    "GF-1",
    "GF-2",
    "QB",
    "WV-2",
    "WV-3",
    "IKONOS",
    "GeoEye-1",
)


def get_gnvq(sensor: str) -> Tuple[np.ndarray, float]:
    """Return (GNyq per MS band, GNyq of PAN) for a sensor name."""
    if sensor not in SENSOR_GNyq:
        raise KeyError(
            f"Unknown sensor {sensor!r}. Available: {sorted(SENSOR_GNyq)}"
        )
    entry = SENSOR_GNyq[sensor]
    return np.asarray(entry["MS"], dtype=np.float64), float(entry["PAN"])
