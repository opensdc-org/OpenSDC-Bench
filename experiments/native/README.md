# Native error checks and SPERR scaling

This experiment uses the 119 fields in [fields.json](fields.json) and the
2026-12-22 dataset selection. Each of the three single-thread backends runs
714 field–bound pairs. Miranda uses FP64 (42 pairs), all others FP32 (672).
Each pair has one warmup and one measured round trip. The driver times each
in-memory API call separately. It saves the measured reconstruction after
both timers, then a separate pass computes quality. No two timing processes
run together. Avoid competing jobs on the selected cores and their SMT siblings.

Build both sets of drivers as described in the [suite README](../../README.md).
Use Linux with numactl and a topology matching [placements.csv](placements.csv).
The supplied plan targets two AMD EPYC 9354 sockets. CPU 27 and memory node 0
are used for the serial run. Adapt the plan explicitly for other systems.
Allow approximately 355 GiB for the 2,142 uncompressed reconstructions.

```bash
python -m pip install -e ./quality
lfcquality build --openmp required --fftw required
python experiments/native/run.py --data /data1/lb/sdrbench --output /scratch/run --decoded /scratch/decoded --phase serial
python experiments/native/run.py --data /data1/lb/sdrbench --output /scratch/run --phase parallel
python experiments/native/quality_pass.py --data /data1/lb/sdrbench --output /scratch/run --decoded /scratch/decoded --workers 14
```

The output directory has one file per layout, codec and field. Add `--resume`
only when continuing the same build and inputs. The lock also keeps offline
quality workers out of the timing phases. Each worker analyzes a single field
with one FFT thread, valid SSIM windows of width 7 and stride 4, nonperiodic
autocorrelation at lags 1, 2, 4 and 8, and a demeaned 64-bin spectrum.
A second FP64 scan checks the violation count and maximum against the driver.
Exact equality to the bound passes. Failed decoding and nonfinite values are errors.
A finite violation stays in the output with `status=violation`. Raw-size counts
use the predicate `compressed_bytes >= original_bytes`, which alone cannot
establish whether a compressor deliberately switched to raw storage.

## SPERR

For 3D, the single-thread preferred edge is min(dimension, 256).
For multiple threads, each edge starts at the next power of two capped at 256.
Following [run_sperr_para](https://github.com/BingluCS/Falcons_PPoPP_Artifacts/blob/986f85d54197662326d436cb343df74205d34254/test/test.py#L226-L247),
halve the remaining thread count after each axis in z, y, x order.
Divide the edge by 2 on the first pass and by 4 on the next.
Set `LFCB_SPERR_THREADS` to a power of two through 64 when invoking a driver
directly. The C API receives an explicit thread count for both operations.
The logged `--chunks` are the preferred sizes in x, y, z order after clipping
to the volume. SPERR can redistribute a remainder at the last block.
A computed zero dimension raises an error. The 2D API has no OpenMP option.

At 1E-3, layouts A, B and C use 8, 32 or 64 workers. A binds threads and memory
to socket 0. B spreads threads over both sockets and keeps pages on node 0.
C uses the same threads as B and interleaves pages on both nodes. A64 uses SMT.
B64 and C64 use all 64 physical cores. D64 is an additional two-socket SMT
control using 32 physical cores. The layout CSV gives the exact OpenMP places.
Aggregate compression ratio divides total input bytes by total encoded bytes.
Compression time sums measured seconds for the 55 fields, excluding warmups.

Run `python experiments/native/export.py /scratch/run` to validate all warmups,
measured rows and matching quality records. The generated `serial.csv`,
`sperr_openmp.csv` and `placements.csv` feed the
[website report builder](https://github.com/opensdc-org/benchmark/tree/main/scripts).
