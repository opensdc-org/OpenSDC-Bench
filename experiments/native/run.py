"""Run the December cohort sequentially. All native API timing happens in the driver."""
import argparse
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
BINS = HERE.parents[1] / "build/typed/bin"
ALPHAS = [f"1e-{i}" for i in range(1, 7)]
SERIAL = dict(layout="S1", threads="1", cpus="27", memory="membind=0",
              OMP_PLACES="{27}", OMP_PROC_BIND="close", OMP_DYNAMIC="FALSE",
              OMP_MAX_ACTIVE_LEVELS="1", OMP_THREAD_LIMIT="1")


def run(args, codec, index, field, plan):
    layout = plan["layout"]
    single = layout == "S1"
    alphas = ALPHAS if single else ["1e-3"]
    kind = "serial" if single else "parallel"
    stem = f"{layout}-{codec}-{index:03}"
    dst = args.output / kind / (stem + ".json")
    prefix = args.decoded / stem if single and args.decoded else None
    if dst.exists():
        if not args.resume:
            raise FileExistsError(dst)
        return
    path = args.data / field["path"]
    if path.stat().st_size != field["bytes"]:
        raise ValueError(str(path))
    threads = plan["threads"]
    env = dict(os.environ, OMP_NUM_THREADS=threads, LFCB_SPERR_THREADS=threads,
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.update({k: v for k, v in plan.items() if k.startswith("OMP_")})
    env.pop("LFCB_RECONSTRUCTION_PREFIX", None)
    if prefix:
        env["LFCB_RECONSTRUCTION_PREFIX"] = str(prefix)
    dtype = "f64" if field["dtype"] == "float64" else "f32"
    cmd = ["numactl", "--physcpubind=" + plan["cpus"], "--" + plan["memory"],
           str(BINS / f"bench_{codec.lower()}_{dtype}"), str(path),
           *map(str, field["shape"]), "1", "1", *alphas]
    start = time.monotonic()
    print(datetime.datetime.now().isoformat(), stem, field["dataset"], field["field"], flush=True)
    with (args.output / "logs" / (stem + ".log")).open("w") as log:
        print(json.dumps(plan), json.dumps(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        observed = 0
        while proc.poll() is None:
            try:
                observed = max(observed, len(os.listdir(f"/proc/{proc.pid}/task")))
            except FileNotFoundError:
                pass
            time.sleep(.05)
    if proc.returncode:
        raise RuntimeError(f"{stem} driver failed ({proc.returncode})")
    rows = [json.loads(line.split("LFCB_RESULT ")[1]) for line in Path(log.name).read_text().splitlines()
            if line.startswith("LFCB_RESULT ")]
    if len(rows) != 2*len(alphas) or observed != int(threads):
        raise ValueError((stem, len(rows), observed))
    for j, r in enumerate(rows):
        expected = float(alphas[j//2]) * (field["max"] - field["min"])
        if (r["codec"] != codec or r["dtype"] != field["dtype"] or r["nonfinite"]
                or r["status"] != ("violation" if r["violations"] else "ok")
                or r["warmup"] != (j % 2 == 0) or r["cpu"] != int(plan["cpus"].split(",")[0])
                or r["absolute_bound"] != expected or r["effective_bound"] != expected
                or r["max_error_ratio"] != r["max_abs_error"]/expected
                or r["threads"] != int(threads)):
            raise ValueError((stem, expected, r))
        r.update(field=field["field"], dataset=field["dataset"], layout=layout,
                 field_index=index, observed_threads=observed)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, allow_nan=False) + "\n")
    tmp.replace(dst)
    print("done", stem, "chunks", rows[-1]["chunks"], "elapsed", round(time.monotonic()-start, 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--decoded", type=Path, help="Export measured reconstructions for offline quality analysis")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--phase", choices=["all", "serial", "parallel"], default="all")
    args = p.parse_args()
    for name in ("serial", "parallel", "logs"):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    if args.decoded:
        args.decoded.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".timing.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fields = json.loads((HERE / "fields.json").read_text())
    with (HERE / "placements.csv").open() as f:
        layouts = list(csv.DictReader(f))
    if args.phase != "serial":
        for plan in layouts:
            for i, field in enumerate(fields):
                if field["shape"][0] > 1:
                    run(args, "SPERR", i, field, plan)
    if args.phase != "parallel":
        for codec in ("SPERR", "PFPL", "SZ3"):
            for i, field in enumerate(fields):
                run(args, codec, i, field, SERIAL)
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
