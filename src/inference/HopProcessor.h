#pragma once
// Interface of the 48 kHz, 480-sample-hop neural speech enhancer used by AudioEngine.
#include <cstdint>

namespace nf {

class HopProcessor {
public:
    virtual ~HopProcessor() = default;

    static constexpr int kSampleRate = 48000;
    static constexpr int kHop = 480;

    // Hop-synchronous latency: output hop k contains input delayed by this many samples
    // when fed exactly one hop at a time.
    virtual int hopLatencySamples() const = 0;

    // Clears all streaming state (real-time safe).
    virtual void reset() noexcept = 0;

    // Consumes kHop input samples and produces kHop output samples. Real-time safe.
    // When `forceFallback` is set (or the model fails internally) the output is the
    // latency-aligned input, cross-faded in and out over the STFT overlap.
    virtual void processHop(const float* in, float* out, bool forceFallback) noexcept = 0;

    // True while the output is (partly) the aligned fallback instead of model output.
    virtual bool inFallback() const noexcept = 0;
    virtual uint64_t failureCount() const noexcept = 0;
    virtual const char* modelName() const noexcept = 0;
};

} // namespace nf
