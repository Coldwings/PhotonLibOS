/*
Copyright 2026 The Photon Authors
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
OF ANY KIND, either express or implied. See the License for details.
*/
#include "../../test/gtest.h"
#include "../fd-events.h"
#include <photon/photon.h>
#include <photon/thread/thread11.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <memory>

class MasterEvents : public ::testing::TestWithParam<uint64_t> {
public:
    void SetUp() override {
        ASSERT_EQ(0, photon::init(photon::INIT_EVENT_EPOLL, photon::INIT_IO_NONE));
    }
    void TearDown() override { photon::fini(); }
};

TEST_P(MasterEvents, empty_and_internal_wakeup_are_zero) {
    std::unique_ptr<photon::MasterEventEngine> engine(photon::new_master_event_engine(GetParam()));
    ASSERT_NE(nullptr, engine);
    for (int i = 0; i < 8; ++i) EXPECT_EQ(0, engine->wait_and_fire_events(0));
    ASSERT_EQ(0, engine->cancel_wait());
    // io_uring may consume its own timeout before the eventfd completion.
    for (int i = 0; i < 8; ++i) EXPECT_EQ(0, engine->wait_and_fire_events(0));
}

TEST_P(MasterEvents, ready_event_is_counted_and_delivered) {
    // Use a separate engine, so the idler cannot consume the event under test.
    std::unique_ptr<photon::MasterEventEngine> engine(photon::new_master_event_engine(GetParam()));
    ASSERT_NE(nullptr, engine);
    int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    ASSERT_GE(fd, 0);
    DEFER(close(fd));
    bool done = false;
    int result = -2;
    auto waiter = photon::thread_create11([&] {
        result = engine->wait_for_fd(fd, photon::EVENT_READ, 100000);
        done = true;
    });
    ASSERT_NE(nullptr, waiter);
    auto join = photon::thread_enable_join(waiter);
    photon::thread_yield_to(waiter);
    EXPECT_FALSE(done);
    EXPECT_EQ(0, eventfd_write(fd, 1));
    ssize_t fired = engine->wait_and_fire_events(0);
    EXPECT_GE(fired, 0);
    if (GetParam() != photon::INIT_EVENT_IOURING) {
        EXPECT_EQ(1, fired); // epoll-ng must not leave this in its private cache.
    }
    while (!done) {
        auto n = engine->wait_and_fire_events(0);
        EXPECT_GE(n, 0);
        if (n > 0) fired += n;
        photon::thread_yield();
    }
    photon::thread_join(join);
    EXPECT_EQ(0, result);
    EXPECT_GT(fired, 0);
    eventfd_t value = 0;
    EXPECT_EQ(0, eventfd_read(fd, &value));
    EXPECT_EQ(1, value);
    for (int i = 0; i < 8; ++i) EXPECT_EQ(0, engine->wait_and_fire_events(0));
}

INSTANTIATE_TEST_SUITE_P(Backends, MasterEvents, ::testing::Values(
    photon::INIT_EVENT_EPOLL, photon::INIT_EVENT_EPOLL_NG
#ifdef PHOTON_URING
    , photon::INIT_EVENT_IOURING
#endif
));
