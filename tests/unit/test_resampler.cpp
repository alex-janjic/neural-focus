#include "TestUtil.h"
#include "audio/Resampler.h"

using namespace nf;

namespace {
std::vector<float> sine(size_t n, double f, double sr, float a = 0.5f) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = a * float(std::sin(2 * M_PI * f * double(i) / sr));
    return x;
}
std::vector<float> runChunks(PolyphaseResampler& r, const std::vector<float>& x, const std::vector<size_t>& chunks) {
    std::vector<float> out(r.maxOutputFor(x.size()) + 64), tmp(r.maxOutputFor(x.size()) + 64);
    size_t pos = 0, w = 0, ci = 0;
    while (pos < x.size()) {
        const size_t n = std::min(chunks[ci++ % chunks.size()], x.size() - pos);
        const size_t k = r.process(x.data() + pos, n, tmp.data(), tmp.size());
        std::copy(tmp.begin(), tmp.begin() + long(k), out.begin() + long(w));
        w += k;
        pos += n;
    }
    out.resize(w);
    return out;
}
} // namespace

class RoundTrip : public ::testing::TestWithParam<double> {};

TEST_P(RoundTrip, IntegerLatencyAndTransparentPassband) {
    const double sr = GetParam();
    ResamplerPair p;
    ASSERT_TRUE(p.configure(sr));
    const int L = p.roundTripLatencyHostSamples();
    const size_t n = size_t(sr);               // 1 s
    // multi-tone in the passband
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i)
        x[i] = 0.2f * float(std::sin(2 * M_PI * 440.0 * double(i) / sr) + std::sin(2 * M_PI * 3100.0 * double(i) / sr) +
                            std::sin(2 * M_PI * 9700.0 * double(i) / sr) + std::sin(2 * M_PI * 16000.0 * double(i) / sr));
    auto mid = runChunks(p.toModel(), x, {1, 7, 128, 333, 64});
    EXPECT_NEAR(double(mid.size()), double(n) * 48000.0 / sr, 2.0);
    auto back = runChunks(p.toHost(), mid, {480});
    ASSERT_GE(back.size(), n - 4);
    // compare against input delayed by the reported integer latency (skip filter warm-up)
    const size_t start = size_t(L) + 4000, len = n - start - 2000;
    const double snr = test::snrDb(x.data() + start - size_t(L), back.data() + start, len);
    EXPECT_GT(snr, 50.0) << "round trip at " << sr << " Hz, latency " << L;
}

TEST_P(RoundTrip, BlockSizeInvariant) {
    const double sr = GetParam();
    ResamplerPair a, b;
    ASSERT_TRUE(a.configure(sr));
    ASSERT_TRUE(b.configure(sr));
    auto x = test::testSignal(20000, sr, 3, 0.1f);
    auto ya = runChunks(a.toModel(), x, {20000});
    auto yb = runChunks(b.toModel(), x, {1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233});
    ASSERT_EQ(ya.size(), yb.size());
    for (size_t i = 0; i < ya.size(); ++i) ASSERT_EQ(ya[i], yb[i]) << i;
}

INSTANTIATE_TEST_SUITE_P(Rates, RoundTrip, ::testing::Values(44100.0, 96000.0));

TEST(Resampler, IdentityAt48k) {
    ResamplerPair p;
    ASSERT_TRUE(p.configure(48000.0));
    EXPECT_TRUE(p.isIdentity());
    EXPECT_EQ(p.roundTripLatencyHostSamples(), 0);
}

TEST(Resampler, RejectsUnsupportedRates) {
    ResamplerPair p;
    EXPECT_FALSE(p.configure(22050.0));
    EXPECT_FALSE(p.configure(192000.0));
}

TEST(Resampler, DecimationRejectsAliases) {
    ResamplerPair p;
    ASSERT_TRUE(p.configure(96000.0));
    auto x = sine(96000, 30000.0, 96000.0);       // above the 24 kHz model Nyquist
    auto y = runChunks(p.toModel(), x, {256});
    const double r = test::rms(y.data() + 2000, y.size() - 4000);
    EXPECT_LT(20 * std::log10(r / 0.3536), -70.0);
}

TEST(Resampler, InterpolationImagesSuppressed44k) {
    ResamplerPair p;
    ASSERT_TRUE(p.configure(44100.0));
    // 23 kHz in the 48 kHz domain cannot be represented at 44.1 kHz; it must be removed.
    auto x = sine(48000, 23000.0, 48000.0);
    auto y = runChunks(p.toHost(), x, {480});
    const double r = test::rms(y.data() + 3000, y.size() - 6000);
    EXPECT_LT(20 * std::log10(r / 0.3536), -60.0);
}
