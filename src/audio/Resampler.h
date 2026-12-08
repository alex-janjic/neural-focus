#pragma once
// Streaming rational polyphase resampler (Kaiser-windowed sinc), real-time safe after
// configure(). Used to run the 48 kHz neural model at 44.1 kHz and 96 kHz host rates.
//
// The prototype filter is linear phase with N taps at the virtual rate fsIn*up, so the
// group delay is exactly (N-1)/2 virtual samples. Filter lengths are chosen by
// ResamplerPair so that the host->48k->host round trip delay is an integer number of
// host samples, which keeps latency-aligned dry/wet blending phase-coherent.
#include <cstddef>
#include <vector>

namespace nf {

class PolyphaseResampler {
public:
    // up/down must be co-prime. numTaps is the prototype length at rate fsIn*up.
    // cutoff is the -6 dB point as a fraction of the virtual Nyquist (fsIn*up/2).
    void configure(int up, int down, int numTaps, double cutoff, double kaiserBeta);
    void reset();

    // Consumes all numIn samples; writes produced samples to out (capacity maxOut) and
    // returns the count. Never writes more than maxOut; maxOutputFor(numIn) is a safe bound.
    size_t process(const float* in, size_t numIn, float* out, size_t maxOut) noexcept;
    // Outputs discarded because a caller passed too small a buffer (must stay 0).
    size_t droppedOutputs() const { return dropped_; }
    size_t maxOutputFor(size_t numIn) const { return (numIn * size_t(up_)) / size_t(down_) + 2; }

    bool isIdentity() const { return up_ == 1 && down_ == 1; }
    int up() const { return up_; }
    int down() const { return down_; }
    // Group delay in output samples (may be fractional).
    double latencyOutputSamples() const { return (double(numTaps_) - 1.0) / 2.0 / double(down_); }
    // Group delay in input samples (may be fractional).
    double latencyInputSamples() const { return (double(numTaps_) - 1.0) / 2.0 / double(up_); }

private:
    int up_ = 1, down_ = 1, numTaps_ = 1, tapsPerPhase_ = 1;
    std::vector<float> phases_;      // [up][tapsPerPhase], reversed for direct dot products
    std::vector<float> history_;     // 2 * tapsPerPhase ring (mirrored)
    size_t histPos_ = 0;
    long phase_ = 0;                 // position of next output in virtual-rate units mod up
    size_t dropped_ = 0;
};

// Host-rate <-> 48 kHz converter pair with an integer round-trip latency.
class ResamplerPair {
public:
    // Returns false for unsupported rates.
    bool configure(double hostRate);
    void reset();
    bool isIdentity() const { return identity_; }
    PolyphaseResampler& toModel() { return down_; }
    PolyphaseResampler& toHost() { return up_; }
    // Total host-sample delay contributed by both converters (integer by construction).
    int roundTripLatencyHostSamples() const { return roundTrip_; }
    // Model-domain samples are hostRate/48000 times as long in host samples.
    double hostPerModel() const { return hostPerModel_; }

private:
    PolyphaseResampler down_, up_;
    bool identity_ = true;
    int roundTrip_ = 0;
    double hostPerModel_ = 1.0;
};

} // namespace nf
