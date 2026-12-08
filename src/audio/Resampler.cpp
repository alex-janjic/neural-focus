#include "Resampler.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace nf {

namespace {
double besselI0(double x) {
    double sum = 1.0, term = 1.0;
    const double q = x * x / 4.0;
    for (int k = 1; k < 64; ++k) {
        term *= q / (double(k) * double(k));
        sum += term;
        if (term < sum * 1e-17) break;
    }
    return sum;
}
} // namespace

void PolyphaseResampler::configure(int up, int down, int numTaps, double cutoff, double kaiserBeta) {
    const int g = std::gcd(up, down);
    up_ = up / g;
    down_ = down / g;
    numTaps_ = std::max(1, numTaps);
    tapsPerPhase_ = (numTaps_ + up_ - 1) / up_;

    std::vector<double> h(size_t(numTaps_), 0.0);
    if (up_ == 1 && down_ == 1 && numTaps_ == 1) {
        h[0] = 1.0;
    } else {
        const double c = (double(numTaps_) - 1.0) / 2.0;
        const double i0b = besselI0(kaiserBeta);
        for (int n = 0; n < numTaps_; ++n) {
            const double x = double(n) - c;
            const double s = x == 0.0 ? 1.0 : std::sin(M_PI * cutoff * x) / (M_PI * cutoff * x);
            const double r = numTaps_ > 1 ? 2.0 * double(n) / (double(numTaps_) - 1.0) - 1.0 : 0.0;
            const double w = besselI0(kaiserBeta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
            h[size_t(n)] = cutoff * s * w;
        }
        // normalise DC gain of every polyphase branch to exactly 1 (interpolation gain = up)
        double total = std::accumulate(h.begin(), h.end(), 0.0);
        for (auto& v : h) v *= double(up_) / total;
    }

    phases_.assign(size_t(up_) * size_t(tapsPerPhase_), 0.0f);
    for (int p = 0; p < up_; ++p)
        for (int k = 0; k < tapsPerPhase_; ++k) {
            const int n = p + k * up_;
            // reversed: index j = T-1-k multiplies the oldest-to-newest history window
            phases_[size_t(p * tapsPerPhase_ + (tapsPerPhase_ - 1 - k))] = n < numTaps_ ? float(h[size_t(n)]) : 0.0f;
        }
    history_.assign(size_t(tapsPerPhase_) * 2, 0.0f);
    reset();
}

void PolyphaseResampler::reset() {
    std::fill(history_.begin(), history_.end(), 0.0f);
    histPos_ = 0;
    phase_ = 0;
    dropped_ = 0;
}

size_t PolyphaseResampler::process(const float* in, size_t numIn, float* out, size_t maxOut) noexcept {
    const size_t T = size_t(tapsPerPhase_);
    size_t produced = 0;
    for (size_t i = 0; i < numIn; ++i) {
        // mirrored ring: newest sample written at histPos_ and histPos_+T, window = [histPos_+1, histPos_+T]
        histPos_ = (histPos_ + 1) % T;
        history_[histPos_] = in[i];
        history_[histPos_ + T] = in[i];
        const float* window = history_.data() + histPos_ + 1;
        while (phase_ < up_) {
            if (produced < maxOut) {
                float acc = 0.0f;
                vDSP_dotpr(phases_.data() + size_t(phase_) * T, 1, window, 1, &acc, T);
                out[produced] = acc;
            }
            ++produced;
            phase_ += down_;
        }
        phase_ -= up_;
    }
    if (produced > maxOut) dropped_ += produced - maxOut;
    return std::min(produced, maxOut);
}

bool ResamplerPair::configure(double hostRate) {
    const long r = std::lround(hostRate);
    hostPerModel_ = hostRate / 48000.0;
    if (r == 48000) {
        identity_ = true;
        roundTrip_ = 0;
        down_.configure(1, 1, 1, 1.0, 0.0);
        up_.configure(1, 1, 1, 1.0, 0.0);
        return true;
    }
    identity_ = false;
    if (r == 96000) {
        // virtual rate 96 kHz both ways; -6 dB at 22 kHz, ~3.4 kHz transition, >85 dB stopband
        constexpr int N = 161;
        const double fc = 22000.0 / 48000.0;
        down_.configure(1, 2, N, fc, 9.0);
        up_.configure(2, 1, N, fc, 9.0);
        roundTrip_ = N - 1;                 // (N-1)/2 + (N-1)/2 host samples
        return true;
    }
    if (r == 44100) {
        // virtual rate 7.056 MHz both ways; N-1 multiple of 160 makes the round trip integral
        constexpr int N = 160 * 64 + 1;
        const double fc = 20000.0 / 3528000.0;
        down_.configure(160, 147, N, fc, 9.0);
        up_.configure(147, 160, N, fc, 9.0);
        roundTrip_ = (N - 1) / 160;
        return true;
    }
    return false;
}

void ResamplerPair::reset() {
    down_.reset();
    up_.reset();
}

} // namespace nf
