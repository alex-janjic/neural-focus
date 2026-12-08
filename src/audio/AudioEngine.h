#pragma once
// Host-rate streaming engine: channel analysis, sample-rate conversion, hop framing,
// synchronous neural inference, latency-aligned dry/wet blending, bypass and safety.
//
// Real-time contract: prepare() allocates; process()/reset() never allocate, lock, block
// or perform I/O. Host block sizes are arbitrary (internally processed in <=128-sample
// chunks), so nothing depends on the host's maximum block size.
#include "../inference/HopProcessor.h"
#include "DelayLine.h"
#include "Resampler.h"
#include "RingBuffer.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace nf {

struct EngineStats {
    std::atomic<float> inputPeak{0}, inputRms{0}, outputPeak{0}, outputRms{0};
    std::atomic<float> reductionDb{0};          // measured energy removed vs aligned input
    std::atomic<bool> reductionValid{false};
    std::atomic<bool> modelActive{false};       // false while in fallback / bypass
    std::atomic<uint64_t> hops{0}, underruns{0}, overruns{0}, overloads{0}, nonFinite{0};
    std::atomic<float> lastHopMs{0}, maxHopMs{0};
    std::atomic<int> minBlock{1 << 30}, maxBlock{0};
};

class AudioEngine {
public:
    static constexpr int kMaxChannels = 2;
    static constexpr int kChunk = 128;

    // Not real-time safe. Returns false for unsupported sample rates / channel counts.
    bool prepare(double sampleRate, int numChannels, HopProcessor* model);
    void reset() noexcept;

    // Real-time safe. strength in [0,1]; bypassed = host/user bypass.
    void process(float* const* channels, int numChannels, int numSamples, float strength, bool bypassed) noexcept;

    // Total input->output delay in host samples (identical for every strength/bypass state).
    int latencySamples() const { return latency_; }
    double sampleRate() const { return sampleRateAtomic_.load(std::memory_order_relaxed); }
    const EngineStats& stats() const { return stats_; }
    EngineStats& stats() { return stats_; }

    // Strength (0..1) to dry share alpha: 0% = dry, 25% ~ -9 dB, 50% ~ -19 dB,
    // 75% ~ -30 dB noise floor limit, 100% = model output only.
    static float dryShareForStrength(float s) noexcept;

    // Test hooks
    void setForceFallbackForTesting(bool f) { forceFallbackTest_ = f; }
    // Overload protection measures wall-clock inference time; disable for bit-exact tests
    // under sanitizers / heavy load where timing is not representative.
    void setOverloadProtection(bool enabled) { overloadProtection_ = enabled; }
    int fifoPrefill() const { return prefill_; }

private:
    void processChunk(float* const* ch, int numCh, int n, bool bypassed) noexcept;
    void updateChannelWeights(const float* const* ch, int numCh, int n) noexcept;
    void pushWet(const float* x, size_t n) noexcept;
    size_t popWet(float* x, size_t n) noexcept;
    int computePrefill();

    HopProcessor* model_ = nullptr;
    double sampleRate_ = 48000.0;
    std::atomic<double> sampleRateAtomic_{48000.0};   // mirror for the UI thread
    int numChannels_ = 1;
    int latency_ = 0;
    int prefill_ = 0;
    ResamplerPair rs_;

    std::vector<float> mono_, modelIn_, hopIn_, hopOut_, hostOut_, wet_;
    int hopFill_ = 0;
    SpscRingBuffer<float> wetRing_;            // host-rate enhanced audio, primed with `prefill_` zeros
    DelayLine dry_[kMaxChannels];
    std::vector<float> dryOut_[kMaxChannels];
    // per-channel wet routing gains, delayed by the latency so they line up with the wet signal
    DelayLine routeDelay_[kMaxChannels];

    // channel routing (smoothed): model input = sum w[c]*x[c]; output wet gain s[c]
    float w_[kMaxChannels] = {1, 0}, wTarget_[kMaxChannels] = {1, 0};
    float s_[kMaxChannels] = {1, 1}, sTarget_[kMaxChannels] = {1, 1};
    double eL_ = 0, eR_ = 0, cLR_ = 0;
    float routeCoef_ = 0.0f;

    // parameter smoothing
    float strengthSmoothed_ = 0.75f, strengthTarget_ = 0.75f, strengthCoef_ = 0.0f;
    float bypassGain_ = 0.0f, bypassStep_ = 0.0f;
    bool firstBlock_ = true;

    // overload protection
    int overloadStreak_ = 0;
    int64_t fallbackSamplesLeft_ = 0;
    bool forceFallbackTest_ = false;
    bool overloadProtection_ = true;
    double ticksToMs_ = 0.0;

    // metering
    double meterIn_ = 0, meterOut_ = 0, meterDry_ = 0, meterCoef_ = 0;
    EngineStats stats_;
};

} // namespace nf
