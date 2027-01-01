"""Exercise real driver control flow using a deliberately noncompliant codec."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/native"
spec = importlib.util.spec_from_file_location("protocol", ROOT / "scripts/native_protocol.py")
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


def test_cohort_and_placement_plan():
    cases = json.loads((EXPERIMENT / "fields.json").read_text())
    assert len(cases) == len({(r["dataset"], r["field"]) for r in cases}) == 119
    assert sum(r["dtype"] == "float32" for r in cases) == 112
    assert sum(r["shape"][0] > 1 for r in cases) == 55
    assert sum(r["elements"] for r in cases) * 6 == 30119308800
    with (EXPERIMENT / "placements.csv").open() as handle:
        plans = list(csv.DictReader(handle))
    assert {r["layout"] for r in plans} == {f"{p}{n}" for p in "ABC" for n in (8, 32, 64)} | {"D64"}
    for p in plans:
        cpus = p["cpus"].split(",")
        assert len(set(cpus)) == len(cpus) == int(p["threads"]) == int(p["OMP_THREAD_LIMIT"])
        assert p["OMP_PLACES"] == ",".join("{" + c + "}" for c in cpus)
        assert p["memory"] == ("interleave=0,1" if p["layout"][0] == "C" else "membind=0")


def test_verifier_rejects_inconsistent_metadata():
    row = dict(alpha=.25, min=0., max=1., absolute_bound=.25, effective_bound=.25,
               max_abs_error=.25, max_error_ratio=1., status="ok", violations=0,
               elements=2, nonfinite=0)
    assert protocol.valid_measurement(row)  # Equality passes.
    for bad in (dict(effective_bound=.249), dict(violations=1), dict(max_error_ratio=.99),
                dict(status="violation"), dict(nonfinite=1), dict(max_abs_error=float("nan"))):
        assert not protocol.valid_measurement({**row, **bad})


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++ drivers")
@pytest.mark.parametrize("folder,fmt", [("native", "f"), ("native_typed", "f"), ("native_typed", "d")])
def test_driver_passes_nominal_and_keeps_violations(tmp_path, folder, fmt):
    adapter = tmp_path / "stub.cpp"
    adapter.write_text(r'''
#include "adapter.hpp"
#include <cstring>
#ifndef LFCB_DOUBLE
using Scalar = float;
#endif
const char* codec_name(){return std::getenv("CODEC");}
Blob compress_api(const Scalar* data, Shape shape, double eps) {
    if (eps != 0.1 && eps != 0.5) throw std::runtime_error("bound changed");
    size_t n = shape.count()*sizeof(Scalar);
    return Blob(std::memcpy(std::malloc(n),data,n),n);
}
Blob decompress_api(const Blob& b, Shape) {
    auto p = static_cast<Scalar*>(std::memcpy(std::malloc(b.bytes),b.data,b.bytes));
    p[0] = 0.5;
    return Blob(p,b.bytes);
}
''')
    exe = tmp_path / "driver"
    src = ROOT / folder
    flags = ["-DLFCB_DOUBLE=1"] if fmt == "d" else []
    subprocess.run(["g++", "-std=c++20", *flags, "-I", str(src), str(src / "driver.cpp"),
                    str(adapter), "-o", str(exe)], check=True)
    raw = tmp_path / "data"
    raw.write_bytes(struct.pack("2" + fmt, 0., 1.))
    for name in ("PFPL", "SPERR", "SZ3"):
        proc = subprocess.run([str(exe), str(raw), "2", "1", "1", "1", "1", ".1", ".5"],
                              env={**os.environ, "CODEC": name, "LFCB_SPERR_THREADS": "1"},
                              check=True, capture_output=True, text=True)
        rows = [json.loads(line.removeprefix("LFCB_RESULT ")) for line in proc.stdout.splitlines()]
        assert [r["status"] for r in rows] == ["violation", "violation", "ok", "ok"]
        assert [r["violations"] for r in rows] == [1, 1, 0, 0]
        assert [r["max_error_ratio"] for r in rows] == [5., 5., 1., 1.]
        assert all(protocol.valid_measurement(r) for r in rows)


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler required")
def test_sperr_chunks_xyz(tmp_path):
    src = tmp_path / "chunks.cpp"
    src.write_text(r'''
#include "sperr_chunks.hpp"
#include <cassert>
using lfcb::sperr_chunks;
int main() {
    using D = std::array<size_t,3>;
    assert((sperr_chunks(1200,1200,98,1)==D{256,256,98}));
    assert((sperr_chunks(1200,1200,98,8)==D{128,128,64}));
    assert((sperr_chunks(500,500,100,32)==D{128,32,16}));
    assert((sperr_chunks(1200,1200,98,64)==D{32,32,16}));
    assert((sperr_chunks(384,384,256,8)==D{128,128,128}));
    assert((sperr_chunks(512,512,512,32)==D{128,32,32}));
    assert((sperr_chunks(512,512,512,64)==D{32,32,32}));
    try { sperr_chunks(4,4,4,64); } catch (const std::invalid_argument&) {return 0;}
    return 1;
}
''')
    exe = tmp_path / "chunks"
    subprocess.run(["g++", "-std=c++20", "-I", str(ROOT / "native"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_progress_separates_overruns_from_driver_failures(tmp_path):
    info = importlib.util.spec_from_file_location("progress", ROOT / "scripts/progress_sdrbench.py")
    module = importlib.util.module_from_spec(info)
    info.loader.exec_module(module)
    (tmp_path / "config.json").write_text(json.dumps(dict(
        datasets=["NYX"], fields=["density"], codecs=["PFPL"], alphas=[.1], repetitions=1)))
    folder = tmp_path / "NYX"
    folder.mkdir()
    (folder / "density__PFPL.jsonl").write_text("".join(
        json.dumps(dict(status="violation", warmup=warm)) + "\n" for warm in [True, False]))
    report = module.progress(tmp_path)
    assert report["violated_runs"] == report["datasets"]["NYX"]["violated_runs"] == 1
    assert report["bad_records"] == report["failed_jobs"] == 0
