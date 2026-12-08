#include "AllocCounter.h"
#include "TestUtil.h"

using namespace nf;
using test::EngineRun;

namespace {
const std::vector<int> kBlockSizes = {1, 16, 32, 64, 128, 256, 480, 512, 1024, 2048};

std::vector<int> randomBlocks(uint32_t seed, int count = 4000) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(1, 2048);
    std::vector<int> b(static_cast<size_t>(count));
    for (auto& v : b) v = d(rng);
    return b;
}

std::vector<std::vector<float>> mono(const std::vector<float>& x) { return {x}; }
} // namespace

TEST(Engine, StrengthMappingIsMonotonicWithExactEndpoints) {
    EXPECT_EQ(AudioEngine::dryShareForStrength(0.0f), 1.0f);
    EXPECT_EQ(AudioEngine::dryShareForStrength(1.0f), 0.0f);
    float prev = 2.0f;
    for (int i = 0; i <= 100; ++i) {
        const float a = AudioEngine::dryShareForStrength(float(i) / 100.0f);
        EXPECT_LT(a, prev);
        prev = a;
    }
    EXPECT_NEAR(20 * std::log10(AudioEngine::dryShareForStrength(0.75f)), -30.4, 1.0);
}

TEST(Engine, RejectsUnsupportedConfigurations) {
    auto m = test::makeModel();
    AudioEngine e;
    EXPECT_FALSE(e.prepare(22050.0, 2, m.get()));
    EXPECT_FALSE(e.prepare(48000.0, 3, m.get()));
    EXPECT_FALSE(e.prepare(48000.0, 2, nullptr));
    EXPECT_TRUE(e.prepare(48000.0, 2, m.get()));
}

class EngineRate : public ::testing::TestWithParam<double> {};

TEST_P(EngineRate, ZeroStrengthIsBitExactDelayedInput) {
    const double sr = GetParam();
    EngineRun r;
    ASSERT_TRUE(r.prepare(sr, 2));
    const int L = r.engine.latencySamples();
    auto x = test::testSignal(size_t(sr * 2), sr, 1, 0.05f);
    auto xr = test::testSignal(size_t(sr * 2), sr, 2, 0.05f);
    std::vector<std::vector<float>> ch = {x, xr};
    r.run(ch, randomBlocks(1), 0.0f);
    for (size_t i = size_t(L); i < x.size(); ++i) {
        ASSERT_EQ(ch[0][i], x[i - size_t(L)]) << i;
        ASSERT_EQ(ch[1][i], xr[i - size_t(L)]) << i;
    }
}

TEST_P(EngineRate, ReportedLatencyMatchesMeasuredDelay) {
    const double sr = GetParam();
    EngineRun r;
    ASSERT_TRUE(r.prepare(sr, 1));
    r.engine.setForceFallbackForTesting(true);     // wet path = aligned input through the whole chain
    const int L = r.engine.latencySamples();
    // band-limited noise (16 kHz windowed-sinc low-pass) so the measurement is valid through
    // the (time-varying) decimation/interpolation chain at 44.1 / 96 kHz
    const size_t n = size_t(sr * 2);
    std::mt19937 rng(17);
    std::normal_distribution<float> nd;
    std::vector<float> w(n + 256), x(n, 0.0f);
    for (auto& v : w) v = nd(rng);
    const int taps = 255;
    const double fc = 16000.0 / sr;
    for (size_t i = 0; i < n; ++i) {
        double acc = 0;
        for (int k = 0; k < taps; ++k) {
            const double t = k - (taps - 1) / 2.0;
            const double h = (t == 0 ? 2 * fc : std::sin(2 * M_PI * fc * t) / (M_PI * t)) * (0.42 - 0.5 * std::cos(2 * M_PI * k / (taps - 1)) + 0.08 * std::cos(4 * M_PI * k / (taps - 1)));
            acc += h * w[i + size_t(k)];
        }
        x[i] = float(0.3 * acc);
    }
    auto ch = mono(x);
    r.run(ch, {77}, 1.0f);                           // 100 %: output = wet path only
    auto xc = [&](int lag) {
        double s = 0;
        for (size_t i = size_t(sr * 0.5); i < n - 10; ++i) s += double(ch[0][i]) * x[i - size_t(lag)];
        return s;
    };
    int best = L - 8;
    for (int lag = L - 8; lag <= L + 8; ++lag) if (xc(lag) > xc(best)) best = lag;
    const double a = xc(best - 1), b = xc(best), c = xc(best + 1);
    const double measured = best + 0.5 * (a - c) / (a - 2 * b + c);
    std::printf("%.0f Hz: reported %d, measured %.3f samples\n", sr, L, measured);
    EXPECT_NEAR(measured, double(L), 0.05) << "measured latency differs from reported at " << sr;
}

TEST_P(EngineRate, WetPathIsAlignedWithDryPath) {
    // In forced fallback the wet path carries the input through resampling/STFT; blending it
    // with the dry path at 50 % must not comb-filter (i.e. it equals the delayed input).
    const double sr = GetParam();
    EngineRun r;
    ASSERT_TRUE(r.prepare(sr, 1));
    r.engine.setForceFallbackForTesting(true);
    const int L = r.engine.latencySamples();
    auto x = test::testSignal(size_t(sr * 2), sr, 5, 0.0f);
    auto ch = mono(x);
    r.run(ch, {300}, 0.5f);
    const size_t start = size_t(L) + size_t(sr * 0.2);
    EXPECT_GT(test::snrDb(x.data() + start - size_t(L), ch[0].data() + start, x.size() - start - 1000), 45.0);
}

TEST_P(EngineRate, OutputIndependentOfHostBlockSize) {
    const double sr = GetParam();
    const auto x48 = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    const auto x = test::toRate(x48, sr);
    std::vector<float> reference;
    for (int b : kBlockSizes) {
        EngineRun r;
        ASSERT_TRUE(r.prepare(sr, 1));
        auto ch = mono(x);
        r.run(ch, {b}, 0.75f);
        if (reference.empty()) { reference = ch[0]; continue; }
        for (size_t i = 0; i < x.size(); ++i) ASSERT_EQ(ch[0][i], reference[i]) << "block " << b << " sample " << i;
        EXPECT_EQ(r.engine.stats().underruns.load(), 0u);
        EXPECT_EQ(r.engine.stats().overruns.load(), 0u);
    }
    EngineRun r;
    ASSERT_TRUE(r.prepare(sr, 1));
    auto ch = mono(x);
    r.run(ch, randomBlocks(99), 0.75f);              // continuously changing block sizes
    for (size_t i = 0; i < x.size(); ++i) ASSERT_EQ(ch[0][i], reference[i]) << "random blocks, sample " << i;
}

INSTANTIATE_TEST_SUITE_P(Rates, EngineRate, ::testing::Values(44100.0, 48000.0, 96000.0));

TEST(Engine, NeverUnderrunsWithSingleSampleBlocks) {
    for (double sr : {44100.0, 48000.0, 96000.0}) {
        EngineRun r;
        ASSERT_TRUE(r.prepare(sr, 1));
        auto ch = mono(test::testSignal(size_t(sr * 3), sr));
        r.run(ch, {1}, 1.0f);
        EXPECT_EQ(r.engine.stats().underruns.load(), 0u) << sr;
        EXPECT_EQ(r.engine.stats().overruns.load(), 0u) << sr;
    }
}

TEST(Engine, StereoDuplicatedMonoMatchesMonoProcessing) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    EngineRun rm, rs;
    ASSERT_TRUE(rm.prepare(48000.0, 1));
    ASSERT_TRUE(rs.prepare(48000.0, 2));
    auto m = mono(x);
    std::vector<std::vector<float>> s = {x, x};
    rm.run(m, {512}, 1.0f);
    rs.run(s, {512}, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        ASSERT_EQ(s[0][i], s[1][i]);
        ASSERT_NEAR(s[0][i], m[0][i], 1e-6f);
    }
}

TEST(Engine, StereoRoutingAvoidsCancellationAndRespectsSilentChannel) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    const size_t n = x.size();
    // anti-phase: R = -L must not cancel (sum would be zero)
    {
        EngineRun r;
        ASSERT_TRUE(r.prepare(48000.0, 2));
        std::vector<float> neg(n);
        for (size_t i = 0; i < n; ++i) neg[i] = -x[i];
        std::vector<std::vector<float>> s = {x, neg};
        r.run(s, {256}, 1.0f);
        const size_t start = n / 2;
        EXPECT_GT(test::rms(s[0].data() + start, n - start), 0.3 * test::rms(x.data() + start, n - start));
        for (size_t i = start; i < n; ++i) ASSERT_NEAR(s[0][i], -s[1][i], 1e-4f);
    }
    // left-only microphone: right output stays silent, left is enhanced
    {
        EngineRun r;
        ASSERT_TRUE(r.prepare(48000.0, 2));
        std::vector<std::vector<float>> s = {x, std::vector<float>(n, 0.0f)};
        r.run(s, {256}, 1.0f);
        const size_t start = n / 2;
        EXPECT_LT(test::rms(s[1].data() + start, n - start), 1e-4);
        EXPECT_GT(test::rms(s[0].data() + start, n - start), 0.3 * test::rms(x.data() + start, n - start));
    }
}

TEST(Engine, StereoRoutingFollowsChannelSwitchWithLatencyAlignment) {
    // microphone moves from the left channel to the right channel mid-stream (12 s of looped speech)
    const auto x4 = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    std::vector<float> x;
    for (int k = 0; k < 3; ++k) x.insert(x.end(), x4.begin(), x4.end());
    const size_t n = x.size(), sw = n / 3;
    std::vector<std::vector<float>> s = {std::vector<float>(n, 0.0f), std::vector<float>(n, 0.0f)};
    for (size_t i = 0; i < n; ++i) (i < sw ? s[0] : s[1])[i] = x[i];
    EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 2));
    r.run(s, {256}, 1.0f);
    const size_t L = size_t(r.engine.latencySamples());
    // the 0.4 s energy analysis needs ~2.8 s for the abandoned channel to fall 30 dB; after that
    // (plus the latency) the left output is silent and the right output carries the speech
    const size_t from = sw + size_t(3.5 * 48000) + L;
    const double ref = test::rms(x.data() + from - L, n - from);
    EXPECT_LT(test::rms(s[0].data() + from, n - from), 0.01 * ref);
    EXPECT_GT(test::rms(s[1].data() + from, n - from), 0.3 * ref);
    // before the switch reaches the output, the right channel stays silent (routing gains are
    // latency-aligned with the wet signal)
    EXPECT_LT(test::rms(s[1].data() + 48000, sw + L - 48000 - 480), 0.01 * test::rms(x.data(), sw));
    for (auto& c : s) for (float v : c) ASSERT_TRUE(std::isfinite(v));
}

TEST(Engine, MultipleInstancesAreIndependent) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    auto y = test::testSignal(x.size(), 48000.0, 8, 0.2f);
    EngineRun solo;
    ASSERT_TRUE(solo.prepare(48000.0, 1));
    auto soloOut = mono(x);
    solo.run(soloOut, {256}, 1.0f);

    EngineRun a, b;
    ASSERT_TRUE(a.prepare(48000.0, 1));
    ASSERT_TRUE(b.prepare(48000.0, 1));
    auto ca = mono(x), cb = mono(y);
    for (size_t pos = 0; pos < x.size(); pos += 256) {      // interleave the two instances
        const int n = int(std::min<size_t>(256, x.size() - pos));
        float* pa = ca[0].data() + pos;
        float* pb = cb[0].data() + pos;
        a.engine.process(&pa, 1, n, 1.0f, false);
        b.engine.process(&pb, 1, n, 1.0f, false);
    }
    for (size_t i = 0; i < x.size(); ++i) ASSERT_EQ(ca[0][i], soloOut[0][i]);
}

TEST(Engine, BypassTransitionsAreSmoothAndLatencyConstant) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 1));
    const int L = r.engine.latencySamples();
    auto ch = mono(x);
    const size_t n = x.size();
    // bypass engaged in [1.0 s, 2.5 s), toggled again in [3.0 s, 3.2 s)
    auto byp = [&](size_t p) { return (p >= 48000 && p < 120000) || (p >= 144000 && p < 153600); };
    r.run(ch, std::vector<int>{333}, [](size_t) { return 1.0f; }, byp);
    // fully bypassed region (after the 20 ms cross-fade) is the exact delayed input
    for (size_t i = 48000 + 2000; i < 120000; ++i) ASSERT_EQ(ch[0][i], x[i - size_t(L)]) << i;
    // no discontinuities: sample-to-sample steps never exceed the largest step of the two signals
    float maxStepIn = 0;
    for (size_t i = 1; i < n; ++i) maxStepIn = std::max(maxStepIn, std::fabs(x[i] - x[i - 1]));
    float maxStepOut = 0;
    for (size_t i = size_t(L) + 1; i < n; ++i) maxStepOut = std::max(maxStepOut, std::fabs(ch[0][i] - ch[0][i - 1]));
    EXPECT_LE(maxStepOut, maxStepIn * 1.05f);
    for (float v : ch[0]) ASSERT_TRUE(std::isfinite(v));
}

TEST(Engine, StrengthChangesAreSmoothed) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 1));
    auto ch = mono(x);
    // strength jumps 0 -> 1 -> 0.25 -> 1 every 0.5 s
    auto st = [](size_t p) { const int k = int(p / 24000) % 4; return k == 0 ? 0.0f : (k == 1 ? 1.0f : (k == 2 ? 0.25f : 1.0f)); };
    r.run(ch, std::vector<int>{128}, st, [](size_t) { return false; });
    float maxStepIn = 0, maxStepOut = 0;
    for (size_t i = 1; i < x.size(); ++i) maxStepIn = std::max(maxStepIn, std::fabs(x[i] - x[i - 1]));
    for (size_t i = 1; i < x.size(); ++i) maxStepOut = std::max(maxStepOut, std::fabs(ch[0][i] - ch[0][i - 1]));
    EXPECT_LE(maxStepOut, maxStepIn * 1.05f);
}

TEST(Engine, ProcessIsAllocationFree) {
    for (double sr : {44100.0, 48000.0, 96000.0}) {
        EngineRun r;
        ASSERT_TRUE(r.prepare(sr, 2));
        std::vector<std::vector<float>> ch = {test::testSignal(size_t(sr), sr), test::testSignal(size_t(sr), sr, 3)};
        r.run(ch, {512}, 0.75f);
        const int sizes[] = {1, 7, 512, 2048, 480};
        float* p[2] = {ch[0].data(), ch[1].data()};
        alloc::arm();
        size_t pos = 0;
        for (int k = 0; pos + 2048 < ch[0].size(); ++k) {
            const int n = sizes[k % 5];
            p[0] = ch[0].data() + pos; p[1] = ch[1].data() + pos;
            r.engine.process(p, 2, n, 0.6f, (k % 40) == 0);
            pos += size_t(n);
        }
        EXPECT_EQ(alloc::disarm(), 0) << sr;
    }
}

TEST(Engine, OutputSafetyWithHostileInput) {
    EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 2));
    const size_t n = 96000;
    std::vector<std::vector<float>> ch(2, std::vector<float>(n));
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-1e6f, 1e6f);
    for (size_t i = 0; i < n; ++i) {
        ch[0][i] = (i % 50 == 0) ? std::numeric_limits<float>::quiet_NaN() : u(rng);
        ch[1][i] = (i % 77 == 0) ? -INFINITY : u(rng) * 1e-30f;
    }
    r.run(ch, {256}, 1.0f);
    for (auto& c : ch) for (float v : c) { ASSERT_TRUE(std::isfinite(v)); ASSERT_LE(std::fabs(v), 8.0f); }
}

TEST(Engine, ResetRestoresInitialBehaviour) {
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    EngineRun r;
    ASSERT_TRUE(r.prepare(48000.0, 1));
    auto a = mono(x), b = mono(x);
    r.run(a, {512}, 0.75f);
    r.engine.reset();
    r.run(b, {512}, 0.75f);
    for (size_t i = 0; i < x.size(); ++i) ASSERT_EQ(a[0][i], b[0][i]);
}
