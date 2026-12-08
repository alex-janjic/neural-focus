#pragma once
// DPDFNet (Ceva-IP) 48 kHz HR streaming speech enhancer on the native NeuralGraph runtime.
//
// Per 480-sample hop (matches the official real_time_demo.py exactly):
//   frame = last 960 input samples * Vorbis window -> 960-pt real FFT (481 bins)
//   graph(spec, state) -> enhanced spectrum, new state      (normalisation, ERB-free
//                                                            magnitude mask and deep filter
//                                                            all live inside the graph)
//   irfft * Vorbis window -> 50 % overlap-add -> 480 output samples
// Hop-synchronous latency is 2400 samples (1 hop framing + 4 hops inside the graph).
#include "HopProcessor.h"
#include "NeuralGraph.h"

#include <Accelerate/Accelerate.h>

#include <atomic>
#include <string>
#include <vector>

namespace nf {

class DpdfnetEnhancer final : public HopProcessor {
public:
    static constexpr int kFft = 960;
    static constexpr int kBins = kFft / 2 + 1;
    static constexpr int kModelDelayFrames = 4;      // spectral delay inside the graph
    static constexpr int kWarmupHops = 8;            // hops discarded after a state reset
    static constexpr int kRampHops = 4;              // hops to fade the model back in

    DpdfnetEnhancer();
    ~DpdfnetEnhancer() override;

    // Not real-time safe. Returns false with a human readable reason on failure.
    bool load(const void* modelBytes, size_t numBytes, std::string& error);
    bool loadFile(const std::string& path, std::string& error);
    bool isLoaded() const { return loaded_; }

    int hopLatencySamples() const override { return kHop * (1 + kModelDelayFrames); }
    void reset() noexcept override;
    void processHop(const float* in, float* out, bool forceFallback) noexcept override;
    bool inFallback() const noexcept override { return gain_ < 1.0f; }
    uint64_t failureCount() const noexcept override { return failures_.load(std::memory_order_relaxed); }
    const char* modelName() const noexcept override { return name_.c_str(); }

    // test hook: corrupts the recurrent state so the next hop produces non-finite output
    void injectFaultForTesting() noexcept;
    size_t stateSize() const { return stateSize_; }

private:
    void resetModelState() noexcept;

    NeuralGraph graph_;
    float* specIn_ = nullptr;
    float* stateIn_ = nullptr;
    const float* specOut_ = nullptr;
    const float* stateOut_ = nullptr;
    size_t stateSize_ = 0;
    std::vector<float> initState_;

    vDSP_DFT_Setup fwd_ = nullptr;
    vDSP_DFT_Setup inv_ = nullptr;
    std::vector<float> window_, inBuf_, frame_, ola_;
    std::vector<float> splitRe_, splitIm_, outRe_, outIm_;
    std::vector<float> mixSpec_;                     // interleaved re/im, kBins*2
    std::vector<float> specHistory_;                 // (kModelDelayFrames+1) x kBins*2 ring
    int histPos_ = 0;

    float gain_ = 1.0f;          // model share of the output spectrum
    int warmup_ = 0;             // hops left before the model may fade back in
    bool lastForced_ = false;
    std::atomic<uint64_t> failures_{0};       // read by the UI thread
    bool loaded_ = false;
    std::string name_ = "DPDFNet";
};

} // namespace nf
