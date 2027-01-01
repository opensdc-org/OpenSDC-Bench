"""Validate the complete run and export only measured per-field records."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from run import ALPHAS, HERE, SERIAL

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from native_protocol import valid_measurement

COLUMNS = ("dataset field dtype codec alpha elements original_bytes compressed_bytes "
           "absolute_bound max_abs_error violations max_error_ratio status layout cpu threads "
           "chunks compress_seconds decompress_seconds nrmse").split()
QUALITY = "ssim pcc spectral_l1 field_acf_delta zero_changes".split()


def extract(root, fields, codec, plan):
    layout = plan["layout"]
    single = layout == "S1"
    bounds = list(map(float, ALPHAS)) if single else [1e-3]
    for i, field in enumerate(fields):
        if not single and field["shape"][0] == 1:
            continue
        stem = f"{layout}-{codec}-{i:03}"
        file = root / ("serial" if single else "parallel") / (stem + ".json")
        rows = json.loads(file.read_text())
        if len(rows) != 2 * len(bounds):
            raise ValueError(f"incomplete warmup or measured coverage in {file}")
        for j, row in enumerate(rows):
            if not (valid_measurement(row)
                    and all(row[k] == field[k] for k in ("dataset", "field", "elements", "dtype", "min", "max"))
                    and row["codec"] == codec and row["original_bytes"] == field["bytes"]
                    and row["alpha"] == bounds[j//2] and row["layout"] == layout
                    and row["observed_threads"] == row["threads"] == int(plan["threads"])
                    and row["cpu"] == int(plan["cpus"].split(",")[0])
                    and row["warmup"] == (j % 2 == 0) and row["repeat"] == j % 2
                    and row["compressed_bytes"] > 0
                    and all(0 < row[k] < math.inf for k in ("compress_seconds", "decompress_seconds"))):
                raise ValueError(f"invalid record in {file} at {j}")
            if row["warmup"]:
                continue
            item = {k: row[k] for k in COLUMNS}
            chunks = row["chunks"]
            if codec == "SPERR" and field["shape"][0] > 1:
                if len(chunks) != 3 or not all(1 <= v <= n for v, n in zip(chunks, reversed(field["shape"]))):
                    raise ValueError(f"invalid chunk size in {file}")
            elif chunks is not None:
                raise ValueError(f"unexpected chunk metadata in {file}")
            item["chunks"] = "x".join(map(str, chunks or []))
            if single:
                analysis = json.loads((root / "quality" / f"{stem}-{j//2}.json").read_text())
                if analysis["measurement"] != row:
                    raise ValueError(f"quality measurement mismatch in {file}")
                item.update(analysis["quality"])
            yield item


def write_csv(file, columns, records):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    fields = json.loads((HERE / "fields.json").read_text())
    with (HERE / "placements.csv").open() as stream:
        layouts = list(csv.DictReader(stream))
    single = [r for c in ("PFPL", "SPERR", "SZ3") for r in extract(args.run, fields, c, SERIAL)]
    parallel = [r for p in layouts for r in extract(args.run, fields, "SPERR", p)]
    if len(single) != 2142 or len(parallel) != 550:
        raise ValueError("incomplete experiment")
    write_csv(args.run / "serial.csv", COLUMNS + QUALITY, single)
    write_csv(args.run / "sperr_openmp.csv", COLUMNS, parallel)
    write_csv(args.run / "placements.csv", list(layouts[0]), layouts)
    print(f"{len(single)} serial cases and {len(parallel)} parallel cases verified")


if __name__ == "__main__":
    main()
