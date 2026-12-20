#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analytic H_b(f_MS) check for the 7 x 4 x 3 configuration grid."""
from __future__ import annotations

import argparse

import numpy as np

from injection_bandwidth import SEVEN_SENSORS, SENSOR_GNyq, h_at_fms, kappa_star


def run(ratios, taps=41):
    criterion = []
    standard = []
    by_sensor = {}
    for sensor in SEVEN_SENSORS:
        gn_ms = np.asarray(SENSOR_GNyq[sensor]["MS"], dtype=np.float64)
        vals_c = []
        vals_1 = []
        for g in gn_ms:
            for ratio in ratios:
                vals_c.append(h_at_fms(float(g), float(ratio), kappa_star(float(g)), taps=taps))
                vals_1.append(h_at_fms(float(g), float(ratio), 1.0, taps=taps))
        criterion.extend(vals_c)
        standard.extend(vals_1)
        by_sensor[sensor] = (float(np.mean(vals_c)), float(np.std(vals_c, ddof=1)))

    print(f"configurations: {len(criterion)}")
    print(
        "criterion kappa*=GNyq+0.44: "
        f"mean={np.mean(criterion):.6f}, std={np.std(criterion, ddof=1):.6f}, "
        f"min={np.min(criterion):.6f}, max={np.max(criterion):.6f}"
    )
    print(
        "standard kappa=1:            "
        f"mean={np.mean(standard):.6f}, std={np.std(standard, ddof=1):.6f}, "
        f"min={np.min(standard):.6f}, max={np.max(standard):.6f}"
    )
    print("per-sensor mean H(f_MS) at the criterion:")
    for sensor, (m, s) in by_sensor.items():
        print(f"  {sensor:10s} mean={m:.6f} std={s:.6f}")
    ok = bool(np.all(np.abs(np.asarray(criterion) - 0.5) < 0.005))
    print("within +/-0.005 of 0.5:", ok)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ratios", nargs="+", type=float, default=[2, 3, 4])
    ap.add_argument("--taps", type=int, default=41)
    args = ap.parse_args()
    raise SystemExit(run(args.ratios, args.taps))


if __name__ == "__main__":
    main()
