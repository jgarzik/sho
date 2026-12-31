"""Check dual-mode npm package results and time matched steady-state work."""

import argparse
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "startup": 1,
    "resolve": 5000,
    "require": 20000,
    "import": 5000,
    "balanced": 20000,
    "expand": 500,
}


def sample(binary, folder, case, count):
    start = time.perf_counter_ns()
    result = subprocess.check_output(
        [binary, "workload.mjs", case, str(count)], cwd=folder,
        timeout=120, text=True
    ).strip()
    if case == "startup":
        return result, time.perf_counter_ns() - start
    checksum, nanos = result.split()
    return checksum, int(nanos)


def compare(folder, binaries, runs, scale):
    ratios = []
    for case, count in CASES.items():
        samples = {binary: [] for binary in binaries}
        expected = None
        for index in range(runs):
            for binary in binaries[::1 if index % 2 == 0 else -1]:
                result, elapsed = sample(binary, folder, case,
                                         max(1, int(count * scale)))
                if expected is None:
                    expected = result
                if result != expected:
                    raise ValueError((case, result, expected))
                samples[binary].append(elapsed / 1e6)
        medians = []
        for name, values in samples.items():
            median = statistics.median(values)
            mad = statistics.median(abs(v - median) for v in values)
            medians.append(median)
            print(case, Path(name).name, f"{median:.4f} ms MAD {mad:.4f}")
        ratio = medians[0] / medians[1]
        print(case, f"{ratio:.4f}x", flush=True)
        if case != "startup":
            ratios.append(ratio)
    print(f"steady geomean {statistics.geometric_mean(ratios):.4f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--shojs", default=ROOT / "target/release/shojs")
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    print("cpu", args.cpu, subprocess.check_output(["node", "-v"], text=True))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "packages"
        shutil.copytree(ROOT / "scripts/packages", folder)
        subprocess.run(["npm", "ci", "--ignore-scripts", "--prefer-offline",
                        "--no-audit", "--no-fund"], cwd=folder, check=True)
        compare(folder, ["node", str(Path(args.shojs).resolve())],
                args.runs, args.scale)


if __name__ == "__main__":
    main()
