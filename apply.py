#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply the post-hoc injection-bandwidth correction to a host output.

Expected shapes
---------------
ms   : (h, w, C)       low-resolution MS, float in [0, 1]
host : (r*h, r*w, C)   full-resolution host output, float in [0, 1]

The PAN image is not needed by this operator.  The correction is applied to
the increment ``host - upsample(ms)``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from injection_bandwidth import correct_host_output
from injection_bandwidth.io import load_array, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms", required=True, help="low-resolution MS (.npy/.npz/.tif)")
    ap.add_argument("--host", required=True, help="full-resolution host output")
    ap.add_argument("--sensor", required=True, help="e.g. GF-2, WV-2, QB, GF-1")
    ap.add_argument("--ratio", type=int, default=4)
    ap.add_argument("--kappa", default="criterion", help="'criterion' or a float")
    ap.add_argument("--taps", type=int, default=41)
    ap.add_argument("--ms-key", default=None, help="array key if --ms is .npz")
    ap.add_argument("--host-key", default=None, help="array key if --host is .npz")
    ap.add_argument("--out", required=True, help="output .npy path")
    args = ap.parse_args()

    if args.kappa.lower() == "criterion":
        kappa = "criterion"
    else:
        try:
            kappa = float(args.kappa)
        except ValueError as exc:
            raise SystemExit("--kappa must be 'criterion' or a number") from exc

    ms = load_array(args.ms, key=args.ms_key)
    host = load_array(args.host, key=args.host_key)
    corrected, info = correct_host_output(
        host,
        ms,
        sensor=args.sensor,
        ratio=args.ratio,
        kappa=kappa,
        taps=args.taps,
        return_info=True,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, corrected.astype(np.float32))

    info = dict(info)
    info["input_ms"] = str(Path(args.ms))
    info["input_host"] = str(Path(args.host))
    info["output"] = str(out)
    meta = out.with_suffix(".json")
    save_json(str(meta), info)
    print("saved:", out)
    print("metadata:", meta)
    print("kappa values:", [round(v, 4) for v in info["kappa_values"]])


if __name__ == "__main__":
    main()
