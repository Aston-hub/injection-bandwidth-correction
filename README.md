# Injection-bandwidth correction: minimal reference implementation

This repository is a small, self-contained reference implementation of the
post-hoc injection-bandwidth correction described in:

> C. Xiao, H. Sun, Y. Liu, and Z. Chen, “A Physical Criterion for Injection
> Bandwidth in Pansharpening and Its Operator-Agnostic Correction,”
> *IEEE Geoscience and Remote Sensing Letters* (manuscript, 2026).

It implements the correction operator, the closed-form bandwidth criterion,
and the 84-configuration half-power check. It is intentionally **minimal**:
the benchmark images, the 22 host methods, and the full metric evaluation used
for Tables I–II of the manuscript are not bundled.

## What is implemented

For a band `b`, the criterion bandwidth is

```text
kappa_b* = GNyq_b + 0.44
```

and the low-pass kernel is a 41-tap Kaiser-windowed Gaussian MTF kernel with
`f_cut = 1 / (r * kappa_b)`. The corrected host output is

```text
F_corr_b = F_up_b
           + HP_b * (F_b - F_up_b - mean(F_b - F_up_b))
           + mean(F_b - F_up_b),
```

where `F_up` is the bicubic upsampling of the low-resolution MS image,
`HP_b = delta - LP_b`, and the mean is taken over the image plane per band.
No PAN image, no host internals, and no training are needed. The result is
clipped to `[0, 1]`.

The implementation matches the internal benchmark code used for the manuscript:
the low-pass kernel is generated in the same way, and the correction uses the
same convolution orientation and replicate boundary handling.

## What is not included

- The 40 test images (GF-2, WV-2, QuickBird, GF-1; ten per sensor) and the
  Wald-degraded copies. They come from the public benchmark of Deng *et al.*
  (2022).
- The 22 host implementations and their outputs.
- PSNR, Q2n, SAM, ERGAS, SCC, QNR, $D_\lambda$, $D_s$, and downstream
  metric code. The correction operator is independent of these metrics.
- The learned-host transfer experiment. The manuscript limits the post-hoc
  validation to 22 classical CS/MRA/hybrid hosts and treats learned hosts as a
  training-time constraint; see §III-D of the manuscript.

Consequently this repository lets a reader regenerate the kernel and apply
the operator to a host output, but it does **not** by itself regenerate
Tables I–II. Those tables require host outputs on the benchmark data.

## Install

Tested with Python 3.9, NumPy 1.24, OpenCV 4.12, and tifffile 2024.8.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run the analytic check (7 sensors × 4 bands × 3 scale ratios, here
r = 2, 3, 4; 84 configurations):

```bash
python verify_criterion.py
```

Expected summary:

```text
configurations: 84
criterion kappa*=GNyq+0.44: mean=0.500409, std=0.001340, min=0.498552, max=0.503337
standard kappa=1:            mean=0.262631, std=0.051483, min=0.203797, max=0.342241
within +/-0.005 of 0.5: True
```

The manuscript reports $0.5003 \pm 0.0013$ for the 84 analytic configurations;
the small difference is from the chosen sensor/ratio table and rounding.

Run the synthetic demo:

```bash
python demo.py
```

It writes `demo_output/` (arrays, RGB previews, and `info.json`). The demo is
for API validation and visualization only; it is not a quality benchmark.
Expected values for the GF-2 example:

```text
H(f_MS) per band: [0.500068, 0.500156, 0.500337, 0.500337]
mean |correction|: 0.004346
```

Apply the operator to your own host output:

```bash
python apply.py \
  --ms path/to/ms_lr.npy \
  --host path/to/host.npy \
  --sensor GF-2 \
  --ratio 4 \
  --out path/to/corrected.npy
```

Use `--ms-key` / `--host-key` when an `.npz` file contains multiple arrays.
`--kappa criterion` is the default; `--kappa 1.0` reproduces the standard
MTF-matched kernel for comparison.

## Input format

- `ms`: low-resolution MS, shape `(h, w, C)`, float in `[0, 1]`.
- `host`: full-resolution host output, shape `(r*h, r*w, C)`, float in `[0, 1]`.
- `C` must not exceed the number of sensor GNyq values (normally four:
  R, G, B, NIR). `C = 3` is accepted and uses the first three bands.
- Supported files: `.npy`, `.npz` (select a key), and `.tif/.tiff`.
  Integer images are divided by the dtype maximum; for quantitative work,
  prepare normalized float arrays rather than relying on automatic scaling.
- Band order is R, G, B, NIR. Sensor names are listed in
  `injection_bandwidth/sensors.py`; the experiments use `GF-2`, `WV-2`, `QB`,
  and `GF-1`.

## Python API

```python
from injection_bandwidth import correct_host_output

corrected, info = correct_host_output(
    host, ms_lr, sensor="GF-2", ratio=4, kappa="criterion", return_info=True
)
# info["kappa_values"], info["h_at_fms"], info["proxy_share_at_fms"]
```

To inspect one band configuration:

```python
from injection_bandwidth import h_at_fms, kappa_star
h_at_fms(gnyq=0.26, ratio=4, kappa=kappa_star(0.26))
```

## Scope and caveats

- The operator is evaluated in the manuscript on 22 classical CS/MRA/hybrid
  hosts. Applying it post hoc to a learned network is intentionally outside
  that empirical claim; the manuscript proposes a training constraint for
  learned hosts.
- The correction filters only the increment over the interpolated baseline.
  It can improve no-reference spectral/spatial metrics, but it is not
  guaranteed to improve PSNR, Q2n, or any downstream metric. Report the full
  metric set before drawing conclusions.
- The paper's exact numeric tables depend on the host implementation, the
  benchmark data, and the 40-image protocol; this minimal package does not
  claim to regenerate them without those inputs.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Benchmark data

The 40-image benchmark used in the manuscript is described in:

> L.-J. Deng, G. Vivone, M. E. Paoletti, G. Scarpa, J. He, Y. Zhang,
> J. Chanussot, and A. Plaza, “Machine learning in pansharpening: A benchmark,
> from shallow to deep networks,” *IEEE Geoscience and Remote Sensing
> Magazine*, vol. 10, no. 3, pp. 279–315, Sep. 2022.

The images are not redistributed here. Prepare paired PAN/MS arrays and host
outputs in the normalized HWC format described above.

## Citation

If you use this code, please cite the manuscript above. A machine-readable
citation is provided in `CITATION.cff`; update the repository URL/DOI after
public release.

## License

MIT License. See `LICENSE`. The kernel construction and sensor-parameter
conventions are adapted from the open-source `py_pansharpening` toolbox;
see `NOTICE.md` for attribution.
