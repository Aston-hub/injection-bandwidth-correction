# Third-party notice

The 41-tap Kaiser-windowed Gaussian MTF kernel construction and the sensor
GNyq parameter conventions follow the open-source `py_pansharpening` toolbox:

- https://github.com/codegaj/py_pansharpening
- MIT License, Copyright (c) 2020 anjing_guo

This package adapts those routines to the closed-form criterion
`kappa_b* = GNyq_b + 0.44` and the increment-only correction of the
accompanying manuscript. It does not include the benchmark images, the 22
host implementations, or the host evaluation metrics from that toolbox.
