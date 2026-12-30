"""Run the native benchmark, quality analysis and field-level consistency checks.

Examples are in README.md. The public result files must be from one unchanged
software build. Run the timing pass before starting quality analysis.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess

CODEC = "IntervalGrid"
DATASET = "Hurricane"
BOUND = 0.1
POINTS = ("compressed_bytes", "rmse", "nrmse", "psnr_db", "pcc", "one_minus_pcc",
          "ssim", "mean_error", "max_abs_error", "power_relative_l1",
          "power_relative_l2", "fourier_relative_l2", "error_acf_mean_abs",
          "field_acf_mean_abs_delta", "quality_seconds")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(benchmark, path):
    with (benchmark / "docs/data/quality/points.csv").open(newline="") as stream:
        hashes = {}
        for row in csv.DictReader(stream):
            if row["dataset"] == DATASET:
                ref = hashes.setdefault(row["field"], row["input_sha256"])
                check(ref == row["input_sha256"], "Mismatch in reference inputs")
    check(len(hashes) == 20, "Expected 20 input fields")
    files = [path / (name + ".f32") for name in sorted(hashes)]
    for f in files:
        check(f.stat().st_size == 100000000 and digest(f) == hashes[f.stem], f.name)
    return files, hashes


def invoke(cmd):
    env = os.environ.copy()
    for name in ["OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[name] = "1"
    return subprocess.run(cmd, text=True, capture_output=True, env=env, check=True,
                          timeout=900).stdout


def verify(raw, cpu):
    check(len(raw) == 6, "Expected one warmup and five measured repeats")
    first = raw[0]
    for k,row in enumerate(raw):
        check(row["codec"] == CODEC and row["alpha"] == BOUND and
              row["dtype"] == "float32" and row["status"] == "ok", "Protocol")
        check(row["warmup"] == (k == 0) and row["repeat"] == k, "Order")
        check(row["original_bytes"] == 100000000 and row["elements"] == 25000000,
              "Input format")
        check(row["cpu"] == cpu and not row["encoder_modified_working_copy"], "Affinity or mutation")
        check(row["absolute_bound"] == row["effective_bound"] ==
              BOUND*(row["max"]-row["min"]), "Range-relative bound")
        check(row["violations"] == row["nonfinite"] == 0 and
              row["max_abs_error"] <= row["absolute_bound"], "Reconstruction")
        for key in ["compressed_bytes", "max_abs_error", "rmse", "mean_error"]:
            check(row[key] == first[key], "Variable reconstruction")
        for key in ["compress_seconds", "decompress_seconds", "compressed_bytes"]:
            check(math.isfinite(row[key]) and row[key] > 0, "Size or time")
        check(math.isclose(row["ratio"], row["original_bytes"]/row["compressed_bytes"],
                           rel_tol=1e-13), "Compression ratio")


def execute(args, files):
    import psutil
    job = psutil.Process()
    job.cpu_affinity([args.cpu])
    check(job.cpu_affinity() == [args.cpu], "Cannot pin the measurement worker")
    executable = str(args.binary.resolve())
    random.Random(42).shuffle(files)
    folder = args.out / args.action
    folder.mkdir(exist_ok=True, parents=True)
    for f in files:
        target = folder / (f.stem + ".json")
        if target.exists():
            continue
        if args.action == "timing":
            raw = invoke([executable, str(f), "100", "500", "500", "5", "1", str(BOUND)])
            rows = [json.loads(line[12:]) for line in raw.splitlines()
                    if line.startswith("LFCB_RESULT ")]
            verify(rows, args.cpu)
        else:
            check(len(list((args.out/"timing").glob("*.json"))) == 20, "Timing is incomplete")
            out = invoke([executable, str(f), str(BOUND)]).strip()
            vals = [float(x) for x in out.split(",")]
            check(len(vals) == len(POINTS) and all(map(math.isfinite, vals)), "Quality record")
            rows = dict(zip(POINTS, vals))
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        print(f.name, args.action, flush=True)


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def audit(folder, files, hashes, cpu):
    perf, quality, measurements = [], [], []
    for f in files:
        name = f.stem + ".json"
        raw = json.loads((folder / "timing" / name).read_bytes())
        verify(raw, cpu)
        m = raw[0]
        q = json.loads((folder / "quality" / name).read_bytes())
        check(set(q) == set(POINTS) and all(math.isfinite(v) for v in q.values()), name)
        check(q["compressed_bytes"] == m["compressed_bytes"], "Different quality stream")
        for key in ["rmse", "nrmse", "psnr_db", "max_abs_error"]:
            check(math.isclose(m[key], q[key], rel_tol=1e-10, abs_tol=1e-300), key + " " + name)
        key = dict(dataset=DATASET, field=f.stem, dtype=m["dtype"], codec=CODEC, alpha=BOUND)
        for rec in raw:
            measurements.append(dict(field=f.stem, **rec))
        perf.append(dict(**key, repetitions=5, elements=m["elements"],
                         original_bytes=m["original_bytes"], mean_compressed_bytes=m["compressed_bytes"],
                         ratio=m["ratio"], bits_per_value=m["bits_per_value"],
                         mean_compress_seconds=statistics.mean(t["compress_seconds"] for t in raw[1:]),
                         mean_decompress_seconds=statistics.mean(t["decompress_seconds"] for t in raw[1:]),
                         nrmse=m["nrmse"], psnr_db=m["psnr_db"], max_abs_error=m["max_abs_error"],
                         absolute_bound=m["absolute_bound"], effective_bound=m["effective_bound"]))
        quality.append(dict(**key, input_sha256=hashes[f.stem], verification="ok",
                            suspected_fill_value=False, duplicate_of="", ratio=m["ratio"],
                            bits_per_value=m["bits_per_value"], absolute_bound=m["absolute_bound"],
                            effective_bound=m["effective_bound"], spectrum_status=0, psnr_status=0,
                            pcc_status=0, ssim_status=0, **q))
    csv_file(folder / "raw.csv", measurements)
    csv_file(folder / "summary_by_field.csv", perf)
    csv_file(folder / "points.csv", quality)
    raw = sum(r["original_bytes"] for r in perf)
    enc = sum(r["mean_compressed_bytes"] for r in perf)
    nrmse = math.sqrt(sum(r["nrmse"]**2 * r["elements"] for r in perf) /
                      sum(r["elements"] for r in perf))
    report = dict(dataset=DATASET, codec=CODEC, alpha=BOUND, cpu=cpu,
                  fields=len(files), rows=len(measurements), measured_repetitions=5,
                  total_original_bytes=raw, total_compressed_bytes=enc, ratio=raw/enc,
                  compression_threads=1, input_hashes_rechecked=True,
                  strict_bound_violations=sum(r["violations"] for r in measurements),
                  psnr_db=-20*math.log10(nrmse), ssim=statistics.median(r["ssim"] for r in quality),
                  pcc=statistics.median(r["pcc"] for r in quality),
                  spectral_l1=statistics.median(r["power_relative_l1"] for r in quality),
                  field_acf_delta=statistics.median(r["field_acf_mean_abs_delta"] for r in quality),
                  max_error_over_range=max(r["max_abs_error"]/r["absolute_bound"]*BOUND for r in perf))
    (folder / "audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    global BOUND
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["timing","quality","audit"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--alpha", type=float, default=0.1, choices=(0.1, 0.01, 0.001))
    args = parser.parse_args()
    BOUND = args.alpha
    files, hashes = inputs(args.root, args.data)
    if args.action == "audit":
        audit(args.out, files, hashes, args.cpu)
    else:
        check(args.binary and args.binary.is_file(), "Missing executable")
        execute(args, files)


if __name__ == "__main__":
    main()
