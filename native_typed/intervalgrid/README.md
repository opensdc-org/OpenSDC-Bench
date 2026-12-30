# IntervalGrid on Hurricane Isabel

Yihao WANG

This experiment evaluates one single-threaded lossy codec on all 20 fields
of Hurricane snapshot 48, at three tolerances. For each field the bound on
absolute error is `alpha * (max - min)`. This permits larger relative errors
at values near zero. Small features may be lost, especially at 1E-1.

## Results on the contributor machine

At each tolerance the input is 2,000,000,000 bytes (500 million float32 values).
Each stream includes its header and decoder initialization bytes. There were
zero pointwise violations across all three reconstructions.

| Alpha | Total bytes | Ratio | Largest error / field range | Aggregate PSNR (dB) | Median SSIM | Highest published ratio (9 methods) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [1E-1](evidence/1E-1) | 2,572,955 | 777.3164 | 0.099996020 | 35.2363 | 0.934854 | 347.1616 (SZ3) |
| [1E-2](evidence/1E-2) | 13,662,013 | 146.3913 | 0.009999645 | 51.8412 | 0.994799 | 111.5484 (Falcons) |
| [1E-3](evidence/1E-3) | 51,555,352 | 38.7933 | 0.000999640 | 69.3752 | 0.999880 | 36.8418 (Falcons) |

The reference ratios are from the
[published December 22 snapshot](https://opensdc-org.github.io/benchmark/data/reports/2026-12-22/results.csv).
Ratios are totals over fields. The model targets compressed size subject to
a pointwise bound. For example, the 1E-2 PSNR is slightly below the published
51.9379 dB for Falcons. These experiments do not establish superior quality
on every measure. The hardware and load differ from the reference environment.
Please remeasure each cell on the cohort machine before including any result.

## Method

Each stream stores a format identifier, three dimensions, both extrema,
a mode and the range coder termination bytes. The first point is coded
relative to the minimum. At each level the decoder fills missing points
along x, then y, then z using reconstructed neighbors. It averages two neighbors
where available and uses the one known value at a boundary. Coarser points
receive a smaller quantization error allowance because later levels reuse them.

The encoder rounds each prediction residual to a multiple of twice the local
allowance, clips the reconstruction to the observed range and verifies the
actual float32 result. The binary range coder adapts its probability counts
according to level, axis, local slope, the preceding residual magnitude and
local variation estimated from two already decoded neighbors.
The same algorithm applies to all fields, without training or reference data
at decode time. Constants have a dedicated mode. For very tight tolerances
and small dynamic ranges relative to the magnitude, the implementation can
fall back to a verbatim stream. The reference implementation is intended for
trusted data, using strict floating-point arithmetic.

The v2 stream changes traversal order, quantization allowances and entropy
contexts. The format identifier also changed. I selected parameters using
compression experiments on Hurricane fields and subvolumes. The same settings
are used throughout these three runs. This is a benchmark-specific study.
Performance on other datasets remains open.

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
c++ -O2 -std=c++17 -ffp-contract=off -include cstdint -I"$Q" -DLFQ_FFTW "$Q/kernels.cpp" "$Q/api.cpp" "$D/verify_grid.cpp" -lfftw3 -o measure
c++ -O2 -std=c++17 -ffp-contract=off "$D/check.cpp" -o check && ./check
for exponent in 1 2 3
do
    out=run-$exponent
    alpha=1e-$exponent
    python "$D/study.py" timing --data /path/to/Hurricane --out "$out" --alpha "$alpha" --binary ./bench
    python "$D/study.py" quality --data /path/to/Hurricane --out "$out" --alpha "$alpha" --binary ./measure
    python "$D/study.py" audit --data /path/to/Hurricane --out "$out" --alpha "$alpha"
done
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

For each bound the unchanged native driver runs one warmup and five timed
repeats per field. The quality pass then performs a fresh encode and decode
and computes LFCQuality metrics, including FFTW spectra. The audit checks
CPU, repeat counts, errors, bounds, input integrity, size and agreement
between passes. The standalone test covers 245 round trips and malformed
streams.

The three single-thread runs overlapped on separate logical CPUs 2, 4 and 6
in order of decreasing tolerance. Other workloads were present. The timing
rows document those runs only. For a controlled timing comparison please run
the loop above sequentially on the target system.

Each linked evidence directory includes the following files.

- `manifest.json` pins both the source and upstream revisions and lists checksums.
- `raw.csv` includes warmups.
- `summary_by_field.csv` excludes warmups.
- `points.csv` contains quality measurements and input hashes.
- `audit.json` gives the aggregate measurements.
