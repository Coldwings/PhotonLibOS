# Cost-based idle polling

The busy-idler path used to collect events only after at least 1ms had elapsed.
A permanently runnable coroutine therefore amplified short I/O waits. epoll-ng
also left freshly reaped events in its private cache until the next call.

The new policy keeps the state inside `idler()`:

- Measure nonblocking probes in raw CPU-counter units. x86-64 uses RDTSC and
  ARM64 uses CNTVCT_EL0. These are approximate samples, with compiler barriers
  but no CPU fences, clock syscalls, frequency calibration, or unit conversion.
- An empty/error result incurs a cooldown of 19 times the estimated probe cost.
  Samples are clipped to half/twice the previous estimate and smoothed with a
  1/8 update. A productive result incurs no cooldown; the idler still yields.
- During cooldown, check the counter every four idler rounds to amortize the
  check itself. Thus a long runnable round can overshoot a short cooldown.
- Retain the existing 1ms wall-clock check as a safety fallback for counter skew
  or an anomalous first sample. It is no longer the normal minimum interval.
- Bypass the cooldown when no runnable work remains. Blocking waits are not
  used as probe-cost samples.

The nominal 5% budget applies to **empty probing**, not all scheduler work or
productive event dispatch. This is not a hard CPU-percentage or latency bound:
OS preemption, counter behavior, and cooperative scheduling still matter.
The original coarse `_rdtsc()` timestamp-update fast path is deliberately kept
unchanged; constructing a full 64-bit counter and then truncating it made that
very frequent path slower with the compiler used below.

`MasterEventEngine::wait_and_fire_events()` now documents a delivered-I/O-event
count, excluding internal wakeup/timeout events (0 for none, -1 on error).
The signature is unchanged. epoll-ng delivers newly reaped events in the same
call; io_uring counts completion deliveries without changing the cascading
reaper's existing return convention. kqueue and F-Stack exclude internal events.
IOCP and the null engine already follow the intended counting convention.

## Running the benchmark

`perf-idle-poll` is Linux-only and uses `NO_REGISTER`: it is not a timing-sensitive
ctest. All waiter coroutines and optional continuously yielding coroutines run
on one vCPU. Each waiter owns a nonblocking timerfd and verifies exactly one
expiration per armed one-shot timer. The benchmark also measures direct empty
probe cost (minimum and average, 20,000 samples) and clock sampling overhead.

Positional arguments:

```text
perf-idle-poll ENGINE PERIOD_US SAMPLES INSTRUMENT DELAY_NS WORK_NS WAITERS SPINNERS BURST
```

Defaults: `epoll 20 2000 0 0 0 1 1 0`.

- `ENGINE`: `epoll`, `epoll-ng`, or `iouring` (explicit engine, no fallback).
- `PERIOD_US=0`: pure-yield throughput for about 500ms; otherwise timer duration.
- `SAMPLES`: observations **per waiter**.
- `INSTRUMENT=1`: wrap the engine to count/time nonblocking probes. This perturbs
  the controller, so use 0 for primary latency/throughput comparisons. Zero
  profiling fields in an uninstrumented run mean "not measured".
- `DELAY_NS`: synthetic extra probe cost; requires instrumentation.
- `WORK_NS`: busy computation before each yield; 0 is the tightest possible loop.
- `WAITERS`: number of timerfd coroutines (64KiB stacks).
- `SPINNERS=0`: no permanently runnable competitors. Values 1 and 4 are also tested.
- `BURST=1`: arm all timerfds for one shared absolute deadline each round, after
  all waiters have reached that round. Use a period long enough to arm the batch;
  the recorded experiments use 2000us. Otherwise waiters independently rearm.

`late_*` measures time from the absolute timer deadline to coroutine resumption,
**not** the requested timer duration. These are closed-loop workloads, not an
open-loop arrival model. Under high concurrency, dispatch and ready-queue delay
are part of the measurement. They cannot all be eliminated by polling sooner.

Build both revisions with the **same benchmark source and compiler options**.
For a fresh baseline worktree:

```sh
git worktree add --detach /tmp/photon-poll-base 1ace4f8b0bfe8cf31f7b9344239fe7968535e1b6
cp thread/test/perf_idle_poll.cpp /tmp/photon-poll-base/thread/test/
cat >> /tmp/photon-poll-base/thread/test/CMakeLists.txt <<'CMAKE'
if (LINUX)
    photon_add_test(perf-idle-poll perf_idle_poll.cpp NO_REGISTER)
endif ()
CMAKE
cmake -S /tmp/photon-poll-base -B /tmp/photon-poll-base-build \
    -DCMAKE_BUILD_TYPE=Release -DPHOTON_BUILD_TESTING=ON -DPHOTON_ENABLE_URING=ON
cmake -S . -B /tmp/photon-poll-new-build \
    -DCMAKE_BUILD_TYPE=Release -DPHOTON_BUILD_TESTING=ON -DPHOTON_ENABLE_URING=ON
cmake --build /tmp/photon-poll-base-build --target perf-idle-poll -j8
cmake --build /tmp/photon-poll-new-build --target perf-idle-poll -j8
python3 thread/test/run_idle_poll.py \
    /tmp/photon-poll-base-build/output/perf-idle-poll \
    /tmp/photon-poll-new-build/output/perf-idle-poll \
    --cpu 2 --runs 3 --samples 1000 --output /tmp/idle-poll.json
```

Use a liburing satisfying the project's capability check; the recorded build
used liburing 2.15 installed under a temporary prefix, with `CMAKE_PREFIX_PATH`,
`URING_INCLUDE_DIRS`, and `URING_LIBRARIES` pointing there. No production policy
switch or test-only scheduler interface is required for the comparison.

The runner alternates build order, pins each process to the same CPU, warms it
for 100ms, and records every run plus executable/library hashes. The full matrix
has 66 configurations per build: timer periods 20/200/2000us, 1/64/256/1024
waiters, idle and mixed workloads, synchronized bursts, compute-before-yield,
and expensive-probe instrumentation. High-concurrency cases use at least eight
observations per waiter. Repeat the longer steady-state checks with:

```sh
python3 thread/test/run_idle_poll.py BASELINE_BINARY CANDIDATE_BINARY \
    --cpu 2 --runs 5 --samples 2000 --focus regressions --output /tmp/idle-poll-focused.json
```

That subset covers pure yield, single idle waits, and 1024 idle waiters with both
independent and synchronized deadlines; it uses at least 64 observations per
waiter. Keep the short and long runs separate, since startup effects differ.

## Recorded results

Measurements on 2026-12-10: Intel Core Ultra 9 285H, Linux 6.18.18.c1274-trim,
GCC 12.2, Release (`-O2 -DNDEBUG`), liburing 2.15. Each benchmark was pinned to
CPU 2; the host's `powersave` governor was left unchanged. No other build or
regression-test job was run alongside the measurements. The CPU was not isolated
from unrelated host activity, so these are local measurements, not universal bounds.

Baseline: `alibaba/main` at `1ace4f8b0bfe8cf31f7b9344239fe7968535e1b6`.
The final matrix has 396 successful process runs (66 configurations × 2 builds ×
3 repeats); the longer follow-up has 120 (12 × 2 × 5). No observations or runs were
discarded. Full per-run values are in [perf_idle_poll_results.csv](perf_idle_poll_results.csv).

For latency tables, minimum is the smallest observed value across repeats, average
is the mean of the per-run averages (equal sample counts within each row), and p99
is the **median of per-run p99s**, not a pooled p99. All latency columns are
additional delay after the timer deadline, in microseconds.

### Short waits with one continuously yielding competitor

| Engine | Before min | Before avg | Before p99 | After min | After avg | After p99 |
| --- | --- | --- | --- | --- | --- | --- |
| epoll | 1103.768 | 1117.656 | 1118.736 | 0.540 | 0.960 | 1.619 |
| epoll-ng | 2159.893 | 2255.297 | 2256.678 | 0.838 | 1.401 | 2.665 |
| iouring | 1044.470 | 1117.605 | 1119.225 | 1.393 | 28.982 | 101.842 |

Requested timer duration: 20us. The near-1ms baseline overhead reflects this
closed-loop workload's phase relationship to the old gate; it is not an assertion
that every arrival distribution has the same mean. epoll-ng's old two-stage reap
also adds a second busy-idler polling interval.

### Independent concurrent waits (epoll, 20us)

| Waiters | Yield competitors | Before min | Before avg | Before p99 | After min | After avg | After p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1.267 | 1.790 | 3.178 | 1.312 | 2.497 | 3.881 |
| 1 | 1 | 1103.768 | 1117.656 | 1118.736 | 0.540 | 0.960 | 1.619 |
| 64 | 0 | 2.900 | 27.398 | 48.556 | 2.251 | 26.106 | 48.047 |
| 64 | 1 | 966.242 | 4416.324 | 4540.330 | 2.560 | 26.136 | 46.924 |
| 256 | 0 | 48.294 | 175.039 | 281.046 | 49.560 | 172.545 | 277.939 |
| 256 | 1 | 989.568 | 17094.870 | 18193.352 | 49.612 | 175.723 | 294.916 |
| 1024 | 0 | 267.936 | 891.382 | 1652.806 | 266.883 | 878.103 | 1557.546 |
| 1024 | 1 | 1537.818 | 68279.366 | 72812.158 | 268.036 | 872.811 | 1564.391 |

### Synchronized bursts (1024 waiters, common deadline 2000us ahead)

| Engine | Yield competitors | Before min | Before avg | Before p99 | After min | After avg | After p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| epoll | 0 | 54.548 | 396.054 | 713.210 | 58.062 | 386.330 | 689.191 |
| epoll | 1 | 178.785 | 36133.028 | 71949.644 | 36.381 | 256.584 | 530.684 |
| epoll-ng | 0 | 85.984 | 756.700 | 1196.941 | 86.876 | 642.283 | 1220.452 |
| epoll-ng | 1 | 1317.046 | 73091.472 | 144765.512 | 62.347 | 516.072 | 1051.483 |
| iouring | 0 | 177.609 | 400.178 | 623.007 | 185.130 | 398.751 | 629.118 |
| iouring | 1 | 148.694 | 963.750 | 1619.703 | 146.286 | 580.036 | 1340.310 |

### Longer idle-workload follow-up

These use 2000 observations for a single waiter, and 64 per waiter at concurrency
1024, repeated five times. They are separate workloads from the shorter matrix.

| Engine | Waiters | Before min | Before avg | Before p99 | After min | After avg | After p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| epoll | 1 | 1.205 | 2.165 | 4.264 | 1.229 | 2.216 | 4.343 |
| epoll | 1024 | 266.211 | 848.580 | 1262.363 | 269.841 | 836.918 | 1209.449 |
| epoll-ng | 1 | 1.651 | 2.704 | 5.295 | 1.569 | 2.659 | 4.865 |
| epoll-ng | 1024 | 530.654 | 1384.041 | 1617.981 | 528.035 | 1388.600 | 1699.322 |
| iouring | 1 | 1.374 | 2.491 | 6.332 | 1.462 | 2.096 | 4.178 |
| iouring | 1024 | 473.262 | 852.485 | 1362.868 | 473.480 | 839.687 | 1443.703 |

Without a permanently runnable competitor, there is little fixed-gate delay
to remove. Some idle-load averages/tails fluctuate or regress; these rows are
retained rather than claiming a universal latency improvement. At 1024 waiters,
event dispatch, rearming, and coroutine scheduling still cost hundreds of us.
With a competitor, promptly processing much more I/O also reduces the CPU time
available to that competitor; that change is not all empty-probe overhead.

### Empty probe costs and computation tradeoff

The following costs are direct empty `wait_and_fire_events(0)` samples after
warmup, from uninstrumented pure-yield runs. The independent `clock_gettime`
measurement overhead is included, not subtracted.

| Engine | Before min ns | Before avg ns | After min ns | After avg ns |
| --- | --- | --- | --- | --- |
| epoll | 60 | 63.57 | 60 | 63.98 |
| epoll-ng | 60 | 63.50 | 63 | 66.06 |
| iouring | 1917 | 2023.50 | 1915 | 2178.61 |

| Engine | Before M yields/s | After M yields/s | Change | Before ns/round | After ns/round |
| --- | --- | --- | --- | --- | --- |
| epoll | 28.153 | 25.583 | -9.13% | 35.53 | 39.12 |
| epoll-ng | 28.504 | 26.096 | -8.45% | 35.08 | 38.32 |
| iouring | 28.073 | 25.957 | -7.54% | 35.64 | 38.53 |

Pure yield is the tightest possible workload. The longer follow-up above is
used for this comparison. Time per round includes scheduler work, not just the
function call. With 2000ns of synthetic computation before each yield, the matrix
instead reports:

| Engine | Before rounds/s | After rounds/s | Change |
| --- | --- | --- | --- |
| epoll | 485123 | 480990 | -0.85% |
| epoll-ng | 484971 | 481057 | -0.81% |
| iouring | 484131 | 461646 | -4.64% |

Instrumented **empty-only** runs separately check the nominal budget. Profiling
adds clock reads and virtual dispatch, so these are not the primary throughput
numbers. Calls with useful events are intentionally not charged this empty budget.

| Engine | Synthetic delay ns | Before probe time | After probe time |
| --- | --- | --- | --- |
| epoll | 0 | 0.013% | 3.541% |
| epoll-ng | 0 | 0.015% | 3.528% |
| iouring | 0 | 0.263% | 5.024% |
| epoll | 2000 | 0.190% | 4.928% |

### Investigating the original pure-yield regression

The first implementation also routed the coarse timestamp check through a full
64-bit counter assembly/shift. On this compiler, the old two independent 32-bit
shifts plus OR became a 64-bit combine, extra register move, and dependent shift.
That happened on the existing yield path, independently of event polling.

Eight shuffled repetitions of the following ablations gave:

| Variant | M yields/s | ns/round |
| --- | --- | --- |
| Original baseline | 28.405 | 35.21 |
| New clock wrapper, original idler | 27.315 | 36.61 |
| New controls, old 1ms gate, no frequent tick read | 27.259 | 36.68 |
| New controls and tick reads, old 1ms gate | 26.548 | 37.67 |
| Initial full policy | 25.385 | 39.39 |
| Initial policy without compiler clobber (diagnostic only) | 25.295 | 39.54 |

These ablations also change generated code layout, so their differences are
approximate attribution, not an additive instruction-cost proof. Removing the
compiler clobber did not improve the result. Restoring the original coarse
counter path did; the final code retains compiler ordering for the new samples
and leaves the old coarse path unchanged. It still pays for more probing and
counter checks, so a residual pure-yield slowdown remains.

The initial 1024-waiter/no-spinner epoll matrix showed average lateness rising
from about 911us to 969us. A longer five-run follow-up gave about 825us to 823us,
with a slightly higher candidate p99. Both observations, all other pre-fix runs,
and the ablations are retained in
[perf_idle_poll_diagnostics.csv](perf_idle_poll_diagnostics.csv); they are not
silently replaced by the final runs or described as a proven universal win.

### Additional check of the low-throughput samples

One pre-refresh five-run io_uring pure-yield set contained two candidate runs
near 20M yields/s and three near 26M/s, giving a 16.3% mean slowdown. This is
retained in the diagnostic CSV. Twelve further alternating, unprofiled pairs
with external frequency sampling averaged 28.499M/s baseline and 25.943M/s
candidate (about 9.0% lower); the 20M/s candidate mode did not recur. A control
using the earlier benchmark duration also averaged 25.937M/s. Therefore the
cached-time refresh corrected the nominal 500ms phase, but does **not** explain
away the earlier slow samples. Their cause remains unconfirmed.

A separate 12-pair perf-counter run also did not reproduce the slow candidate
mode. Those counters include startup/warmup as well as the yield phase and are
not an additive scheduler-cost accounting. External frequency samples and the
counter observations are retained in
[perf_idle_poll_profile.csv](perf_idle_poll_profile.csv). No low sample is removed
from any reported aggregate. The performance claim is local to these runs;
particularly, a universal single-digit throughput regression is not established.

### Artifact identity

- baseline benchmark SHA-256: `33c6f5945b709ceeffe90030669cc7ccc656537aeaf19ecb015bc9cde231a627`
- baseline libphoton SHA-256: `6ea877993486e402139b0a69642d5618b1724098ba5d9d2b96445de4986014aa`
- candidate benchmark SHA-256: `33c6f5945b709ceeffe90030669cc7ccc656537aeaf19ecb015bc9cde231a627`
- candidate libphoton SHA-256: `69daeb15333a25821eb3e7f6daf0e5aea6344a581c58d3134da824aa154690aa`

### Validation

- Linux Release build with io_uring enabled: passed.
- `test-fd-events`: 6 cases passed, exercising empty probes, internal wakes,
  and delivered-event counts on epoll, epoll-ng, and io_uring.
- `test-iouring`: all 20 enabled cases passed, including completion-order and
  cancellation/draining regressions; no enabled case was skipped.
- `test-thread`: all 70 cases passed, including scheduler, timeout, synchronization,
  and work-stealing cases. The three ctest binaries completed in 85.34 seconds.
- ARM64 `thread.cpp` cross-compilation with GCC 12 and `-O2 -Wall -Werror`: passed.
  ARM64 runtime performance was not measured on this x86 host.
- Optional x86 mimic-vDSO path: compiled with its existing assignment-in-condition
  warning demoted using `-Wno-error=parentheses`; no new error was found. The pure
  extraction commit was also compile-checked with this path enabled.
- kqueue/F-Stack counting changes were source-checked, not runtime-tested here;
  IOCP needs no counting change and was not run on this Linux host.
- Final benchmark source was built identically against both libraries and all
  516 final process runs completed without a timer/read/probe error.
