#include "audio/DelayLine.h"
#include "audio/RingBuffer.h"

#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

using nf::SpscRingBuffer;

TEST(RingBuffer, CapacityRoundsUpAndReportsSpace) {
    SpscRingBuffer<float> rb(100);
    EXPECT_GE(rb.capacity(), 100u);
    EXPECT_EQ(rb.readAvailable(), 0u);
    EXPECT_EQ(rb.writeAvailable(), rb.capacity());
}

TEST(RingBuffer, PushPopPreservesOrderAcrossWrap) {
    SpscRingBuffer<int> rb(7);
    int next = 0, expect = 0;
    for (int round = 0; round < 1000; ++round) {
        int in[5];
        for (int& v : in) v = next++;
        ASSERT_EQ(rb.push(in, 5), 5u);
        int out[5];
        ASSERT_EQ(rb.pop(out, 5), 5u);
        for (int v : out) ASSERT_EQ(v, expect++);
    }
}

TEST(RingBuffer, OverrunIsBoundedAndDetected) {
    SpscRingBuffer<int> rb(8);
    std::vector<int> big(100, 1);
    const size_t written = rb.push(big.data(), big.size());
    EXPECT_EQ(written, rb.capacity());          // never writes past capacity
    EXPECT_EQ(rb.writeAvailable(), 0u);
    EXPECT_FALSE(rb.push(1));
}

TEST(RingBuffer, UnderrunReturnsShortRead) {
    SpscRingBuffer<int> rb(8);
    rb.push(42);
    int out[4] = {};
    EXPECT_EQ(rb.pop(out, 4), 1u);
    EXPECT_EQ(out[0], 42);
    EXPECT_EQ(rb.pop(out, 4), 0u);
}

TEST(RingBuffer, PeekAndDiscard) {
    SpscRingBuffer<int> rb(16);
    for (int i = 0; i < 10; ++i) rb.push(i);
    int out[3];
    EXPECT_EQ(rb.peek(out, 3), 3u);
    EXPECT_EQ(out[2], 2);
    EXPECT_EQ(rb.readAvailable(), 10u);
    EXPECT_EQ(rb.discard(4), 4u);
    rb.pop(out, 1);
    EXPECT_EQ(out[0], 4);
}

TEST(RingBuffer, ConcurrentProducerConsumerKeepsOrder) {
    SpscRingBuffer<uint32_t> rb(1024);
    constexpr uint32_t kTotal = 2'000'000;
    std::atomic<bool> ok{true};
    std::thread consumer([&] {
        uint32_t expect = 0, buf[64];
        while (expect < kTotal) {
            const size_t n = rb.pop(buf, 64);
            for (size_t i = 0; i < n; ++i)
                if (buf[i] != expect++) ok = false;
        }
    });
    uint32_t next = 0, buf[37];
    while (next < kTotal) {
        uint32_t n = std::min<uint32_t>(37, kTotal - next);
        for (uint32_t i = 0; i < n; ++i) buf[i] = next + i;
        next += uint32_t(rb.push(buf, n));
    }
    consumer.join();
    EXPECT_TRUE(ok.load());
}

TEST(DelayLine, DelaysExactly) {
    nf::DelayLine d;
    d.setDelay(37, 64);
    std::vector<float> in(500), out(500);
    for (size_t i = 0; i < in.size(); ++i) in[i] = float(i + 1);
    for (size_t off = 0; off < in.size(); off += 23) {
        const size_t n = std::min<size_t>(23, in.size() - off);
        d.process(in.data() + off, out.data() + off, n);
    }
    for (size_t i = 0; i < out.size(); ++i) EXPECT_EQ(out[i], i < 37 ? 0.0f : in[i - 37]);
}
