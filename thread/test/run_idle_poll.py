#!/usr/bin/env python3
"""Alternate identical perf-idle-poll workloads between two library builds.

No dependencies beyond Python's standard library and Linux taskset. Both binaries
must be built from the same perf source. The JSON retains every run, including
errors; timings are descriptive, not pass/fail thresholds.
"""
import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=pathlib.Path)
    parser.add_argument("candidate", type=pathlib.Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--focus", choices=("all", "regressions"), default="all")
    args = parser.parse_args()
    if args.runs < 1 or args.samples < 1:
        parser.error("runs and samples must be positive")
    builds = {name: getattr(args, name).resolve() for name in ("baseline", "candidate")}
    report = {
        "platform": platform.platform(), "cpu": args.cpu,
        "cpuinfo": pathlib.Path("/proc/cpuinfo").read_text(),
        "builds": {name: {"binary": str(path), "sha256": digest(path),
                           "library_sha256": digest(path.parent / "libphoton.so")}
                   for name, path in builds.items()},
        "runs": [],
    }
    # engine, period (us), instrument, probe delay (ns), work (ns), waiters,
    # spinning threads, synchronized burst, samples per waiter.
    workloads = []
    for engine in ("epoll", "epoll-ng", "iouring"):
        workloads += [(engine, p, 0, 0, 0, 1, 1, 0, args.samples) for p in (0, 20, 200, 2000)]
        workloads += [(engine, p, 0, 0, 2000, 1, 1, 0, args.samples) for p in (0, 20)]
        workloads += [(engine, 0, 1, 0, 0, 1, 1, 0, args.samples)]
        workloads += [(engine, 20, 0, 0, 0, 1, 0, 0, args.samples)]
        workloads += [(engine, 20, 0, 0, 0, 1, 4, 0, args.samples)]
        for waiters in (64, 256, 1024):
            samples = max(8, args.samples // waiters)
            for spinners in (0, 1):
                workloads += [(engine, 20, 0, 0, 0, waiters, spinners, 0, samples)]
                workloads += [(engine, 2000, 0, 0, 0, waiters, spinners, 1, samples)]
    workloads += [("epoll", 20, 1, 0, 0, 1, 1, 0, args.samples)]
    workloads += [("epoll", p, 1, 2000, 0, 1, 1, 0, args.samples) for p in (0, 20)]
    if args.focus == "regressions":
        workloads = [w for w in workloads if w[2:5] == (0, 0, 0) and
                     ((w[1] == 0) or (w[6] == 0 and w[5] in (1, 1024)))]
        workloads = [w[:-1] + (max(64, w[-1]),) for w in workloads]
    for repeat in range(args.runs):
        for workload in workloads:
            order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
            for name in order:
                engine, period, instrument, delay, work, waiters, spinners, burst, samples = workload
                cmd = ["taskset", "-c", str(args.cpu), str(builds[name]), engine,
                       str(period), str(samples), str(instrument), str(delay), str(work),
                       str(waiters), str(spinners), str(burst)]
                started = time.time()
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                values = {}
                for line in result.stdout.splitlines():
                    if line.startswith(("engine=", "elapsed_ms=")):
                        for field in line.split():
                            key, value = field.split("=", 1)
                            try:
                                values[key] = float(value) if "." in value else int(value)
                            except ValueError:
                                values[key] = value
                report["runs"].append({"build": name, "repeat": repeat, "command": cmd,
                                       "started": started, "exit_code": result.returncode,
                                       "values": values, "stdout": result.stdout, "stderr": result.stderr})
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(name, repeat, workload, "rc=", result.returncode,
                      "late_avg_ns=", values.get("late_avg_ns"),
                      "yields/s=", values.get("yields_per_sec"), flush=True)
                if result.returncode or "elapsed_ms" not in values:
                    raise SystemExit("benchmark failed; see retained JSON output")


if __name__ == "__main__":
    main()
