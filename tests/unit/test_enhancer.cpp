#include "AllocCounter.h"
#include "TestUtil.h"

using namespace nf;

namespace {
std::vector<float> runHops(DpdfnetEnhancer& m, const std::vector<float>& x, bool force = false) {
    std::vector<float> y(x.size(), 0.0f);
    for (size_t i = 0; i + 480 <= x.size(); i += 480) m.processHop(x.data() + i, y.data() + i, force);
    return y;
}
bool allFinite(const std::vector<float>& v) {
    for (float f : v) if (!std::isfinite(f)) return false;
    return true;
}
} // namespace

TEST(Enhancer, FallbackIsPerfectReconstructionDelayedByHopLatency) {
    auto m = test::makeModel();
    auto x = test::testSignal(48000, 48000.0, 9, 0.05f);
    auto y = runHops(*m, x, /*force=*/true);
    const int L = m->hopLatencySamples();
    ASSERT_EQ(L, 2400);
    double maxErr = 0;
    for (size_t i = size_t(L) + 960; i < y.size(); ++i) maxErr = std::max(maxErr, double(std::fabs(y[i] - x[i - size_t(L)])));
    EXPECT_LT(maxErr, 2e-6);
}

TEST(Enhancer, ProcessHopIsAllocationFree) {
    auto m = test::makeModel();
    auto x = test::testSignal(480 * 60, 48000.0);
    std::vector<float> y(480);
    m->processHop(x.data(), y.data(), false);
    alloc::arm();
    for (size_t i = 0; i + 480 <= x.size(); i += 480) m->processHop(x.data() + i, y.data(), false);
    EXPECT_EQ(alloc::disarm(), 0);
}

TEST(Enhancer, HandlesSilenceLowLevelClippingAndNonFinite) {
    auto m = test::makeModel();
    const size_t n = 48000;
    std::vector<float> silence(n, 0.0f), tiny(n), clip(n), nan(n);
    auto s = test::testSignal(n, 48000.0);
    for (size_t i = 0; i < n; ++i) {
        tiny[i] = 1e-9f * s[i];
        clip[i] = s[i] > 0 ? 1.0f : -1.0f;
        nan[i] = (i % 97 == 0) ? std::numeric_limits<float>::quiet_NaN() : ((i % 101 == 0) ? INFINITY : s[i]);
    }
    for (auto* sig : {&silence, &tiny, &clip, &nan}) {
        m->reset();
        auto y = runHops(*m, *sig);
        EXPECT_TRUE(allFinite(y));
        float peak = 0;
        for (float v : y) peak = std::max(peak, std::fabs(v));
        EXPECT_LT(peak, 4.0f);
    }
    m->reset();
    auto y = runHops(*m, silence);
    EXPECT_LT(test::rms(y.data(), y.size()), 1e-6);
}

TEST(Enhancer, RecoversFromInferenceFailure) {
    auto m = test::makeModel();
    auto x = test::testSignal(48000 * 2, 48000.0, 4, 0.05f);
    std::vector<float> y(x.size());
    for (size_t i = 0; i + 480 <= x.size(); i += 480) {
        if (i == 480 * 50) m->injectFaultForTesting();
        m->processHop(x.data() + i, y.data() + i, false);
    }
    EXPECT_EQ(m->failureCount(), 1u);
    EXPECT_TRUE(allFinite(y));
    EXPECT_FALSE(m->inFallback()) << "model should have faded back in";
    // around the fault the output must stay continuous (no large jumps)
    float maxStep = 0;
    for (size_t i = 480 * 45; i < 480 * 75; ++i) maxStep = std::max(maxStep, std::fabs(y[i] - y[i - 1]));
    float sigStep = 0;
    for (size_t i = 1; i < x.size(); ++i) sigStep = std::max(sigStep, std::fabs(x[i] - x[i - 1]));
    EXPECT_LT(maxStep, 2.0f * sigStep + 0.05f);
}

TEST(Enhancer, ResetMakesOutputReproducible) {
    auto m = test::makeModel();
    auto x = test::testSignal(48000, 48000.0, 2, 0.1f);
    auto a = runHops(*m, x);
    m->reset();
    auto b = runHops(*m, x);
    for (size_t i = 0; i < a.size(); ++i) ASSERT_EQ(a[i], b[i]);
}

TEST(Enhancer, RepeatedInitAndShutdown) {
    for (int i = 0; i < 20; ++i) {
        auto m = test::makeModel();
        std::vector<float> x(480, 0.01f), y(480);
        m->processHop(x.data(), y.data(), false);
        EXPECT_TRUE(std::isfinite(y[0]));
    }
}

TEST(Enhancer, UnloadedModelPassesAlignedAudio) {
    DpdfnetEnhancer m;   // never loaded
    auto x = test::testSignal(48000, 48000.0);
    auto y = runHops(m, x);
    const int L = m.hopLatencySamples();
    for (size_t i = size_t(L) + 960; i < y.size(); ++i) ASSERT_NEAR(y[i], x[i - size_t(L)], 2e-6);
    std::string err;
    std::vector<uint8_t> junk(64, 0);
    EXPECT_FALSE(m.load(junk.data(), junk.size(), err));
}
