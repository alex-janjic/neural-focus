// Long-running and lifecycle tests of the full streaming engine.
#include "TestUtil.h"

#include <atomic>
#include <chrono>
#include <thread>

using namespace nf;

TEST(Streaming, TenMinutesContinuousProcessingStaysStable) {
    test::EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 2));
    r.engine.setOverloadProtection(true);
    const auto speech = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    const size_t total = size_t(48000) * 600;
    std::vector<float> L(512), R(512);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> bs(16, 1024);
    size_t pos = 0;
    double outE = 0, inE = 0;
    while (pos < total) {
        const int n = int(std::min<size_t>(size_t(bs(rng)) & ~size_t(0), std::min<size_t>(512, total - pos)));
        for (int i = 0; i < n; ++i) { L[size_t(i)] = speech[(pos + size_t(i)) % speech.size()]; R[size_t(i)] = L[size_t(i)]; }
        float* p[2] = {L.data(), R.data()};
        r.engine.process(p, 2, n, 0.75f, false);
        for (int i = 0; i < n; ++i) {
            ASSERT_TRUE(std::isfinite(L[size_t(i)]));
            outE += double(L[size_t(i)]) * L[size_t(i)];
            inE += double(speech[(pos + size_t(i)) % speech.size()]) * speech[(pos + size_t(i)) % speech.size()];
        }
        pos += size_t(n);
    }
    const auto& s = r.engine.stats();
    EXPECT_EQ(s.underruns.load(), 0u);
    EXPECT_EQ(s.overruns.load(), 0u);
    EXPECT_EQ(s.nonFinite.load(), 0u);
    EXPECT_EQ(s.hops.load(), total / 480);
    EXPECT_GT(outE, 0.05 * inE);       // speech is still there after 10 minutes
    std::printf("10 min: hops %llu, max hop %.2f ms, overloads %llu\n", (unsigned long long) s.hops.load(),
                double(s.maxHopMs.load()), (unsigned long long) s.overloads.load());
}

TEST(Streaming, RepeatedPrepareAndReconfigure) {
    auto m = test::makeModel();
    AudioEngine e;
    for (int i = 0; i < 30; ++i) {
        const double sr = (i % 3 == 0) ? 44100.0 : ((i % 3 == 1) ? 48000.0 : 96000.0);
        ASSERT_TRUE(e.prepare(sr, 1 + (i % 2), m.get()));
        std::vector<float> a(700, 0.1f), b(700, 0.1f);
        float* p[2] = {a.data(), b.data()};
        e.process(p, 1 + (i % 2), 700, 0.75f, (i % 4) == 0);
        for (float v : a) ASSERT_TRUE(std::isfinite(v));
    }
}

TEST(Streaming, AbruptNoiseOnsetAndLevelExtremes) {
    test::EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 1));
    const auto speech = test::loadWav("tests/audio/ref_clean_48k.wav").data[0];
    std::vector<float> x(speech.size());
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    for (size_t i = 0; i < x.size(); ++i) {
        const float noise = i > x.size() / 2 ? 0.2f * nd(rng) : 0.0f;             // sudden loud noise
        const float gain = (i / 24000) % 3 == 0 ? 0.01f : ((i / 24000) % 3 == 1 ? 1.0f : 3.0f);   // -40 dB .. +10 dB
        x[i] = gain * speech[i] + noise;
    }
    std::vector<std::vector<float>> ch = {x};
    r.run(ch, {256}, 1.0f);
    for (float v : ch[0]) { ASSERT_TRUE(std::isfinite(v)); ASSERT_LE(std::fabs(v), 8.0f); }
}

// Mirrors the plug-in threading model: the audio thread runs the engine while the UI thread
// polls meters/stats and a host thread automates parameters through atomics (TSan target).
TEST(Streaming, ConcurrentUiPollingAndParameterAutomation) {
    test::EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 2));
    std::atomic<float> strength{0.75f};
    std::atomic<bool> bypass{false}, done{false};
    std::thread ui([&] {
        double acc = 0;
        while (!done.load()) {
            const auto& s = r.engine.stats();
            acc += s.inputPeak.load() + s.outputRms.load() + s.reductionDb.load() + double(s.hops.load()) + s.maxHopMs.load();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        EXPECT_TRUE(std::isfinite(acc));
    });
    std::thread host([&] {
        for (int i = 0; i < 400 && !done.load(); ++i) {
            strength.store(float(i % 101) / 100.0f);
            bypass.store(i % 50 == 0);
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    std::vector<float> L(256), R(256);
    for (size_t pos = 0; pos + 256 <= x.size(); pos += 256) {
        std::copy(x.begin() + long(pos), x.begin() + long(pos + 256), L.begin());
        R = L;
        float* p[2] = {L.data(), R.data()};
        r.engine.process(p, 2, 256, strength.load(), bypass.load());
    }
    done.store(true);
    host.join();
    ui.join();
}
