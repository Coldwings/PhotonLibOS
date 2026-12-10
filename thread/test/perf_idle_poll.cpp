/*
Copyright 2026 The Photon Authors
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
OF ANY KIND, either express or implied. See the License for details.
*/

// Linux-only, deliberately not registered with ctest. Build/run the SAME file
// against the baseline and candidate libraries. Pin both runs to the same CPU.
// Usage: perf-idle-poll epoll|epoll-ng|iouring period_us samples instrument delay_ns work_ns waiters spinners burst quiet_us variable_work
// period_us=0 measures pure yield throughput for 500ms. Otherwise a continuously
// yielding thread competes with a thread repeatedly arming/waiting on a timerfd.
// instrument=1 wraps the engine to count/time probes (perturbs the controller);
// use instrument=0 for primary latency/throughput comparisons. delay_ns adds a
// synthetic cost to nonblocking probes, for the expensive-engine experiment.
// work_ns adds computation before each yield (0 means the tightest yield loop).
// waiters is the number of timerfd coroutines; samples is PER WAITER.
// spinners=0 tests an otherwise idle vCPU; burst=1 arms all fds to the same
// absolute deadline each round (use a period long enough to arm the batch).
// quiet_us sleeps before each independent timer arm, exercising the first event
// after empty polling. variable_work cycles computation through 0/1/25 * work_ns.
#include <photon/photon.h>
#include <photon/io/fd-events.h>
#include <photon/common/alog.h>
#include "../thread11.h"
#include <sys/timerfd.h>
#include <unistd.h>
#include <time.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

struct Stats {
    uint64_t count = 0, sum = 0, minimum = UINT64_MAX;
    void add(uint64_t v) { ++count; sum += v; minimum = std::min(minimum, v); }
    double mean() const { return count ? double(sum) / count : 0; }
    uint64_t min() const { return count ? minimum : 0; }
};

class Meter : public photon::MasterEventEngine {
public:
    photon::MasterEventEngine* engine;
    Stats probes;
    uint64_t empty = 0, errors = 0, delay;
    Meter(photon::MasterEventEngine* e, uint64_t d) : engine(e), delay(d) {}
    int wait_for_fd(int fd, uint32_t interests, photon::Timeout timeout) override {
        return engine->wait_for_fd(fd, interests, timeout);
    }
    int cancel_wait() override { return engine->cancel_wait(); }
    std::string_view get_engine_name() const override { return engine->get_engine_name(); }
    ssize_t wait_and_fire_events(uint64_t timeout) override {
        if (timeout) return engine->wait_and_fire_events(timeout);
        auto start = ns();
        if (delay) while (ns() - start < delay) {}
        auto n = engine->wait_and_fire_events(0);
        probes.add(ns() - start);
        empty += n == 0;
        errors += n < 0;
        return n;
    }
};

int main(int argc, char** argv) {
    const char* name = argc > 1 ? argv[1] : "epoll";
    uint64_t period = argc > 2 ? strtoull(argv[2], nullptr, 10) : 20;
    uint64_t samples = argc > 3 ? strtoull(argv[3], nullptr, 10) : 2000;
    bool instrument = argc > 4 && atoi(argv[4]);
    uint64_t delay = argc > 5 ? strtoull(argv[5], nullptr, 10) : 0;
    uint64_t work = argc > 6 ? strtoull(argv[6], nullptr, 10) : 0;
    size_t waiters = argc > 7 ? strtoull(argv[7], nullptr, 10) : 1;
    size_t spinners = argc > 8 ? strtoull(argv[8], nullptr, 10) : 1;
    bool burst = argc > 9 && atoi(argv[9]);
    uint64_t quiet = argc > 10 ? strtoull(argv[10], nullptr, 10) : 0;
    bool variable_work = argc > 11 && atoi(argv[11]);
    uint64_t engine = !strcmp(name, "epoll") ? photon::INIT_EVENT_EPOLL :
                      !strcmp(name, "epoll-ng") ? photon::INIT_EVENT_EPOLL_NG :
                      !strcmp(name, "iouring") ? photon::INIT_EVENT_IOURING : 0;
    if (!engine || !samples || !waiters || samples > SIZE_MAX / waiters ||
        (delay && !instrument) || (quiet && burst)) {
        fprintf(stderr, "invalid engine/samples/waiters; delay requires instrument=1\n");
        return 2;
    }
    set_log_output_level(ALOG_ERROR);
    if (photon::init(engine, photon::INIT_IO_NONE) < 0) return 1;
    DEFER(photon::fini());
    auto original = photon::get_vcpu()->master_event_engine;
    Meter meter(original, delay);
    if (instrument) photon::get_vcpu()->master_event_engine = &meter;
    DEFER(photon::get_vcpu()->master_event_engine = original);

    // Warm up this CPU before sampling costs; leave governor settings untouched.
    auto warmup = ns();
    while (ns() - warmup < 100000000) {
        if (original->wait_and_fire_events(0) < 0) return 1;
    }
    Stats clock_cost, probe_cost;
    for (int i = 0; i < 20000; ++i) {
        auto start = ns();
        clock_cost.add(ns() - start);
        start = ns();
        if (original->wait_and_fire_events(0) < 0) return 1;
        probe_cost.add(ns() - start);
    }
    printf("engine=%s period_us=%lu samples=%lu instrument=%d delay_ns=%lu work_ns=%lu waiters=%zu spinners=%zu burst=%d quiet_us=%lu variable_work=%d "
           "clock_min_ns=%lu clock_avg_ns=%.2f probe_min_ns=%lu probe_avg_ns=%.2f\n",
           name, period, samples, instrument, delay, work, waiters, spinners, burst, quiet, variable_work, clock_cost.min(), clock_cost.mean(),
           probe_cost.min(), probe_cost.mean());
    meter.probes = {}; meter.empty = meter.errors = 0;

    bool stop = false, failed = false;
    uint64_t yields = 0, deadline = 0;
    std::vector<int> fds;
    DEFER(for (auto fd : fds) close(fd));
    if (period) {
        for (size_t i = 0; i < waiters; ++i) {
            int fd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
            if (fd < 0) { perror("timerfd_create"); return 1; }
            fds.push_back(fd);
        }
    }
    std::vector<uint64_t> late(period ? samples * waiters : 0);
    photon::semaphore ready, done;
    auto arm = [](int fd, uint64_t at) {
        itimerspec spec{};
        spec.it_value.tv_sec = at / 1000000000;
        spec.it_value.tv_nsec = at % 1000000000;
        return timerfd_settime(fd, TFD_TIMER_ABSTIME, &spec, nullptr);
    };
    std::vector<photon::thread*> threads;
    std::vector<photon::join_handle*> joins;
    DEFER({
        stop = true;
        for (auto th : threads) photon::thread_interrupt(th);
        for (auto join : joins) photon::thread_join(join);
    });
    auto add = [&](photon::thread* th) {
        if (!th) return false;
        threads.push_back(th);
        joins.push_back(photon::thread_enable_join(th));
        return true;
    };
    for (size_t i = 0; i < spinners; ++i) {
        if (!add(photon::thread_create11([&] {
            while (!stop) {
                if (work) {
                    auto start = ns();
                    auto span = variable_work ? work * (yields % 3 == 0 ? 0 : yields % 3 == 1 ? 1 : 25) : work;
                    while (ns() - start < span) {}
                }
                ++yields;
                photon::thread_yield();
            }
        }))) return 1;
    }
    if (period) {
        for (size_t i = 0; i < waiters; ++i) {
            // Small explicit stacks keep the 1024-waiter case inexpensive.
            if (!add(photon::thread_create11(64 * 1024, [&, i] {
                for (uint64_t j = 0; j < samples && !stop; ++j) {
                    uint64_t at = 0;
                    if (burst) {
                        // The coordinator arms fds only after all waiters have
                        // reached this round. No ready spinner is required.
                        ready.signal(1);
                    } else {
                        if (quiet) photon::thread_usleep(quiet);
                        at = ns() + period * 1000;
                        if (arm(fds[i], at) < 0) {
                            perror("timerfd_settime"); failed = true; break;
                        }
                    }
                    if (photon::wait_for_fd_readable(fds[i], 5000000) < 0) {
                        if (!stop) { perror("wait_for_fd_readable"); failed = true; }
                        break;
                    }
                    auto resumed = ns();
                    if (burst) at = deadline;
                    uint64_t expirations;
                    if (read(fds[i], &expirations, sizeof(expirations)) != sizeof(expirations) ||
                        expirations != 1 || resumed < at) {
                        fprintf(stderr, "timerfd read/deadline invariant failed\n");
                        failed = true; break;
                    }
                    // Closed-loop one-shot timers: no coalescing, but this is
                    // not an open-loop arrival/tail-latency model.
                    late[i * samples + j] = resumed - at;
                    if (burst) done.signal(1);
                }
                if (!burst || failed) done.signal(1);
            }))) return 1;
        }
    }
    // Warmup deliberately does not schedule Photon, so refresh its cached time
    // before constructing the pure-yield sleep timeout.
    photon::__update_now();
    auto begin = ns();
    if (!period) {
        photon::thread_usleep(500000);
    } else if (burst) {
        for (uint64_t j = 0; j < samples && !failed; ++j) {
            if (ready.wait(waiters, 5000000) < 0) return 1;
            deadline = ns() + period * 1000;
            for (auto fd : fds) {
                if (arm(fd, deadline) < 0) { perror("timerfd_settime"); return 1; }
            }
            if (done.wait(waiters, 5000000) < 0) return 1;
        }
    } else {
        if (done.wait(waiters, 120000000) < 0) return 1;
    }
    if (failed) return 1;
    auto elapsed = ns() - begin;
    Stats latency;
    for (auto v : late) latency.add(v);
    std::sort(late.begin(), late.end());
    auto p99 = late.empty() ? 0 : late[(late.size() - 1) * 99 / 100];
    printf("elapsed_ms=%.3f yields=%lu yields_per_sec=%.0f late_min_ns=%lu "
           "late_avg_ns=%.2f late_p99_ns=%lu late_max_ns=%lu "
           "probes=%lu zero_returns=%lu errors=%lu poll_min_ns=%lu poll_avg_ns=%.2f poll_pct=%.3f\n",
           elapsed / 1e6, yields, yields * 1e9 / elapsed, latency.min(), latency.mean(),
           p99, late.empty() ? 0 : late.back(), meter.probes.count, meter.empty,
           meter.errors, meter.probes.min(), meter.probes.mean(), meter.probes.sum * 100.0 / elapsed);
    return meter.errors ? 1 : 0;
}
