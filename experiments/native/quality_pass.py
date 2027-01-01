"""Postprocess saved single-thread decodes only after timing has stopped."""
import argparse
import fcntl
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from lfcquality import analyze

from run import ALPHAS, HERE


def check_arrays(x, y, bound):
    violations = changed = 0
    maximum = 0.0
    for offset in range(0, x.size, 1 << 20):
        a, b = x[offset:offset+(1 << 20)], y[offset:offset+(1 << 20)]
        err = np.abs(np.subtract(b, a, dtype=np.float64))
        if not np.isfinite(err).all():
            raise ValueError("nonfinite reconstruction error")
        maximum = max(maximum, float(err.max()))
        violations += int(np.count_nonzero(err > bound))
        changed += int(np.count_nonzero((a == 0) & ((b != 0) | (np.signbit(a) != np.signbit(b)))))
    return violations, maximum, changed


def compute(job):
    field, path, decoder, output, row = job
    if output.exists():
        result = json.loads(output.read_text())
        if result["measurement"] != row:
            raise ValueError(f"stale quality record {output}")
        return
    shape = field["shape"]
    if shape[0] == 1:
        shape = shape[1:]
    if path.stat().st_size != field["bytes"] or decoder.stat().st_size != field["bytes"]:
        raise ValueError(f"input size mismatch {decoder}")
    x, y = (np.memmap(p, mode="r", dtype=field["dtype"]) for p in (path, decoder))
    count, maximum, changed = check_arrays(x, y, row["absolute_bound"])
    if count != row["violations"] or maximum != row["max_abs_error"]:
        raise ValueError(f"independent check failed for {decoder}")
    metrics = analyze(x.reshape(shape), y.reshape(shape), threads=1, fft_threads=1,
                      lags=(1, 2, 4, 8), boundary="valid", ssim_window=7, ssim_stride=4,
                      spectral_bins=64, spectral_demean=True)["metrics"]
    if not math.isclose(metrics["psnr"]["nrmse"], row["nrmse"], rel_tol=1e-8, abs_tol=1e-18):
        raise ValueError(f"NRMSE mismatch {decoder}")
    values = dict(ssim=metrics["ssim"]["value"], pcc=metrics["pcc"]["value"],
                  spectral_l1=metrics["spectral"]["power_relative_l1"],
                  field_acf_delta=metrics["autocorrelation"]["summary"]["mean_absolute_delta"],
                  zero_changes=changed)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(measurement=row, quality=values, metrics=metrics),
                              allow_nan=False) + "\n")
    tmp.replace(output)
    print(output.stem, flush=True)


def tasks(args):
    fields = json.loads((HERE / "fields.json").read_text())
    for i, field in enumerate(fields):
        for codec in ("SPERR", "PFPL", "SZ3"):
            stem = f"S1-{codec}-{i:03}"
            source = args.output / "serial" / (stem + ".json")
            rows = [r for r in json.loads(source.read_text()) if not r["warmup"]]
            if [r["alpha"] for r in rows] != list(map(float, ALPHAS)):
                raise ValueError(f"incomplete measurements {source}")
            for j, row in enumerate(rows):
                yield (field, args.data / field["path"], args.decoded / f"{stem}.{j}.1.bin",
                       args.output / "quality" / f"{stem}-{j}.json", row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    lock = (args.output / ".timing.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "quality").mkdir(exist_ok=True)
    jobs = list(tasks(args))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(compute, jobs):
            pass
    print("Complete", len(jobs))


if __name__ == "__main__":
    main()
