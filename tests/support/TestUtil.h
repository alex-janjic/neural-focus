#pragma once
#include "WavFile.h"
#include "audio/AudioEngine.h"
#include "inference/DpdfnetEnhancer.h"
#include "inference/ModelLoader.h"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace nf::test {

inline const std::vector<uint8_t>& modelBytes() {
    static std::vector<uint8_t> bytes = [] {
        std::vector<uint8_t> b;
        std::string err;
        if (!readVerifiedFile(NF_MODEL_PATH, NF_MODEL_SHA256, b, err)) throw std::runtime_error(err);
        return b;
    }();
    return bytes;
}

inline std::unique_ptr<DpdfnetEnhancer> makeModel() {
    auto m = std::make_unique<DpdfnetEnhancer>();
    std::string err;
    const auto& b = modelBytes();
    if (!m->load(b.data(), b.size(), err)) throw std::runtime_error(err);
    return m;
}

inline Wav loadWav(const std::string& rel) {
    Wav w;
    std::string err;
    if (!readWav(std::string(NF_SOURCE_DIR) + "/" + rel, w, err)) throw std::runtime_error(err);
    return w;
}

// Sum of two sines + noise, deterministic.
inline std::vector<float> testSignal(size_t n, double sr, uint32_t seed = 1, float noise = 0.02f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i)
        x[i] = 0.3f * float(std::sin(2 * M_PI * 220.0 * double(i) / sr)) + 0.15f * float(std::sin(2 * M_PI * 1830.0 * double(i) / sr)) + noise * nd(rng);
    return x;
}

// Resample a 48 kHz signal to `sr` with linear-phase polyphase filtering (test input only).
inline std::vector<float> toRate(const std::vector<float>& x48, double sr) {
    if (std::lround(sr) == 48000) return x48;
    ResamplerPair p;
    p.configure(sr);
    // toHost converts 48k -> sr
    std::vector<float> out(p.toHost().maxOutputFor(x48.size()) + 16);
    out.resize(p.toHost().process(x48.data(), x48.size(), out.data(), out.size()));
    return out;
}

inline double snrDb(const float* ref, const float* x, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; ++i) { s += double(ref[i]) * ref[i]; e += double(ref[i] - x[i]) * (ref[i] - x[i]); }
    return 10.0 * std::log10((s + 1e-30) / (e + 1e-30));
}

inline double rms(const float* x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += double(x[i]) * x[i];
    return std::sqrt(s / double(std::max<size_t>(n, 1)));
}

// Runs an engine over interleaved-free channel data with a block-size schedule.
struct EngineRun {
    std::unique_ptr<DpdfnetEnhancer> model = makeModel();
    AudioEngine engine;
    bool prepare(double sr, int ch) {
        const bool ok = engine.prepare(sr, ch, model.get());
        engine.setOverloadProtection(false);
        return ok;
    }
    // blocks: sizes cycled; strengthFn(sampleIndex) -> strength; bypassFn(sampleIndex) -> bool
    template <typename SFn, typename BFn>
    void run(std::vector<std::vector<float>>& chans, const std::vector<int>& blocks, SFn strengthFn, BFn bypassFn) {
        const size_t n = chans[0].size();
        size_t pos = 0, bi = 0;
        std::vector<float*> ptrs(chans.size());
        while (pos < n) {
            const size_t b = std::min<size_t>(size_t(blocks[bi++ % blocks.size()]), n - pos);
            for (size_t c = 0; c < chans.size(); ++c) ptrs[c] = chans[c].data() + pos;
            engine.process(ptrs.data(), int(chans.size()), int(b), strengthFn(pos), bypassFn(pos));
            pos += b;
        }
    }
    void run(std::vector<std::vector<float>>& chans, const std::vector<int>& blocks, float strength, bool bypass = false) {
        run(chans, blocks, [=](size_t) { return strength; }, [=](size_t) { return bypass; });
    }
};

} // namespace nf::test
