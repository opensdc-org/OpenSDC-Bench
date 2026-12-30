# IntervalGrid on Hurricane Isabel

Yihao WANG

This experiment evaluates a single-threaded, error-bounded lossy codec for
finite 3-D float32 arrays at a range-relative tolerance of 0.1. All 20 fields
in Hurricane snapshot 48 are included. The bound for each value in a field
is 0.1 times that field's maximum minus minimum, i.e. `0.1 * (max - min)`.
The codec does not enforce relative error per nonzero sample.

## Result on the contributor machine

| Measurement | Result |
| --- | ---: |
| Input bytes (500 million values) | 2,000,000,000 |
| Encoded bytes including stream headers | 4,018,024 |
| Ratio of total bytes | 497.757106 |
| Maximum absolute error divided by field range | 0.099996020 |
| Values outside the prescribed error bound | 0 |
| Aggregate PSNR | 39.898621 dB |
| Median field SSIM | 0.975315 |
| Median field correlation | 0.996071 |

These measurements are for review. The [published snapshot](https://opensdc-org.github.io/benchmark/data/reports/2026-12-22/results.csv)
lists nine methods in this cell, with the largest ratio of 347.1616 for SZ3.
The measurements here use different hardware. Please remeasure on the cohort
machine before admitting any result. No timing comparison across machines
or claim about other fields, error bounds or application accuracy is intended.
A high global range tolerance can erase small features.

## Method

Each stream stores a format identifier, three dimensions, both extrema,
a mode and the range coder termination bytes. The first point is coded
relative to the minimum. At each level the decoder fills missing points
along each axis using reconstructed neighbors. It averages two neighbors
where available and uses the one known value at a boundary. Coarser points
receive a smaller quantization error allowance because later levels reuse them.

The encoder rounds each prediction residual to a multiple of twice the local
allowance, clips the reconstruction to the observed range and verifies the
actual float32 result. The binary range coder adapts its probability counts
according to level, axis, local slope and the preceding residual magnitude.
The same algorithm applies to all fields, without training or reference data
at decode time. Constants have a dedicated mode. For very tight tolerances
and small dynamic ranges relative to the magnitude, the implementation can
fall back to a verbatim stream. The reference implementation is intended for
trusted data, using strict floating-point arithmetic.

## Reproduction

Start at the repository root. Obtain the [SDRBench Hurricane data](https://huggingface.co/datasets/sdrbench/hurricane-isabel)
following the [project manifest](../../datasets/sdrbench-fields.json).
Place the 20 little-endian float32 files for step 48 in one directory,
using the field name from the project's quality table followed by `.f32`
(e.g. `CLOUDf48.bin.f32`). Each file is 100 × 500 × 500 in C order.
The script checks every file against the SHA-256 hashes in
`docs/data/quality/points.csv` on each pass.

Suggested Linux commands use a C++17 compiler, FFTW3 development files,
Python 3.11+ and psutil. Use a new output directory for every build. Each
pass can resume an interrupted run by skipping existing field files. Choose
an available logical processor with `--cpu` on all three calls if needed.

```sh
D=native_typed/intervalgrid
Q=quality/src/lfcquality/native
c++ -O2 -std=c++17 -ffp-contract=off -include string -Inative_typed native_typed/driver.cpp "$D/intervalgrid.cpp" -o bench
c++ -O2 -std=c++17 -ffp-contract=off -I"$Q" -DLFQ_FFTW "$Q/kernels.cpp" "$Q/api.cpp" "$D/verify_grid.cpp" -lfftw3 -o measure
c++ -O2 -std=c++17 -ffp-contract=off "$D/check.cpp" -o check && ./check
python "$D/study.py" timing --data /path/to/Hurricane --out run --binary ./bench
python "$D/study.py" quality --data /path/to/Hurricane --out run --binary ./measure
python "$D/study.py" audit --data /path/to/Hurricane --out run
```

I ran the evidence build on Windows x64 with an AMD Ryzen 7 H 260,
MSVC 19.44.35207, Python 3.14.6, psutil 7.2.2 and FFTW 3.3.11 (conda-forge
win-64, nompi_hfc231d2_102). The driver build used
`/O2 /fp:precise /std:c++17 /EHsc /FIstring /I native_typed /I native_typed/intervalgrid/windows`.
The last directory supplies a Windows implementation of `sched_getcpu`.
The quality executable links double-precision FFTW with
`/DLFQ_FFTW /DFFTW_DLL /FIcstdint` and the native quality headers.
The Linux commands above are provided for portability and have not been
benchmarked here.

## Auditing the measurements

The unchanged native driver runs one warmup and five timed repeats per field
on logical CPU 2. The separate quality pass performs a new encode and decode
and computes LFCQuality metrics, including FFTW spectra. The audit checks
CPU, repeat counts, errors, bounds, input integrity, size and agreement
between the two passes. The small standalone test covers 245 round trips
and checks several malformed streams.

- [Manifest](evidence/manifest.json) pins both the codec and upstream revisions.
- [Raw timing](evidence/raw.csv) includes warmups.
- [Field timing summaries](evidence/summary_by_field.csv) exclude warmups.
- [Quality results](evidence/points.csv) include the input hashes.
- [Audit totals](evidence/audit.json) use the ratio of total byte counts.
