#include "DpdfnetEnhancer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace nf {

namespace {
bool parseFloats(const std::string& s, std::vector<float>& out) {
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        try {
            out.push_back(std::stof(tok));
        } catch (...) {
            return false;
        }
    }
    return true;
}
} // namespace

DpdfnetEnhancer::DpdfnetEnhancer() {
    fwd_ = vDSP_DFT_zrop_CreateSetup(nullptr, kFft, vDSP_DFT_FORWARD);
    inv_ = vDSP_DFT_zrop_CreateSetup(fwd_, kFft, vDSP_DFT_INVERSE);
    window_.resize(kFft);
    for (int i = 0; i < kFft; ++i) {
        const double s = std::sin(M_PI * (i + 0.5) / kFft);
        window_[size_t(i)] = float(std::sin(0.5 * M_PI * s * s));
    }
    inBuf_.assign(kFft, 0.0f);
    frame_.assign(kFft, 0.0f);
    ola_.assign(kFft, 0.0f);
    splitRe_.assign(kFft / 2, 0.0f);
    splitIm_.assign(kFft / 2, 0.0f);
    outRe_.assign(kFft / 2, 0.0f);
    outIm_.assign(kFft / 2, 0.0f);
    mixSpec_.assign(kBins * 2, 0.0f);
    specHistory_.assign(size_t(kModelDelayFrames + 1) * kBins * 2, 0.0f);
}

DpdfnetEnhancer::~DpdfnetEnhancer() {
    if (inv_) vDSP_DFT_DestroySetup(inv_);
    if (fwd_) vDSP_DFT_DestroySetup(fwd_);
}

bool DpdfnetEnhancer::loadFile(const std::string& path, std::string& error) {
    loaded_ = false;
    if (!graph_.loadFile(path, error)) return false;
    return load(nullptr, 0, error);
}

bool DpdfnetEnhancer::load(const void* modelBytes, size_t numBytes, std::string& error) {
    loaded_ = false;
    if (!fwd_ || !inv_) { error = "FFT setup failed"; return false; }
    if (modelBytes && !graph_.load(modelBytes, numBytes, error)) return false;
    if (!graph_.isLoaded()) { error = "model not loaded"; return false; }

    const auto& meta = graph_.metadata();
    auto metaIs = [&](const char* k, const char* v) { auto it = meta.find(k); return it != meta.end() && it->second == v; };
    if (!metaIs("sample_rate", "48000") || !metaIs("n_fft", "960") || !metaIs("hop_length", "480") || !metaIs("model_type", "dpdfnet") || !metaIs("window_type", "vorbis")) {
        error = "model is not a 48 kHz / 960 / 480 / vorbis DPDFNet stream";
        return false;
    }
    size_t specN = 0, specOutN = 0, stN = 0, stOutN = 0;
    specIn_ = graph_.tensor("spec", &specN);
    stateIn_ = graph_.tensor("state_in", &stN);
    specOut_ = graph_.tensor("spec_e", &specOutN);
    stateOut_ = graph_.tensor("state_out", &stOutN);
    if (!specIn_ || !stateIn_ || !specOut_ || !stateOut_ || specN != size_t(kBins * 2) || specOutN != specN || stN != stOutN || stN == 0) {
        error = "model tensors do not match the DPDFNet streaming interface";
        return false;
    }
    stateSize_ = stN;

    std::vector<float> erb, spec;
    auto e = meta.find("erb_norm_init");
    auto s = meta.find("spec_norm_init");
    if (e == meta.end() || s == meta.end() || !parseFloats(e->second, erb) || !parseFloats(s->second, spec) || erb.size() + spec.size() > stateSize_) {
        error = "model metadata lacks valid normalisation init state";
        return false;
    }
    initState_.assign(stateSize_, 0.0f);
    std::copy(erb.begin(), erb.end(), initState_.begin());
    std::copy(spec.begin(), spec.end(), initState_.begin() + long(erb.size()));
    auto p = meta.find("profile");
    name_ = "DPDFNet";
    if (stateSize_ == 56436) name_ = "DPDFNet-2 48 kHz";
    else if (stateSize_ == 90228) name_ = "DPDFNet-8 48 kHz";
    (void)p;
    loaded_ = true;
    reset();
    return true;
}

void DpdfnetEnhancer::resetModelState() noexcept {
    if (stateIn_) std::memcpy(stateIn_, initState_.data(), stateSize_ * sizeof(float));
}

void DpdfnetEnhancer::reset() noexcept {
    resetModelState();
    std::fill(inBuf_.begin(), inBuf_.end(), 0.0f);
    std::fill(ola_.begin(), ola_.end(), 0.0f);
    std::fill(specHistory_.begin(), specHistory_.end(), 0.0f);
    histPos_ = 0;
    gain_ = loaded_ ? 1.0f : 0.0f;
    warmup_ = 0;
    lastForced_ = false;
}

void DpdfnetEnhancer::injectFaultForTesting() noexcept {
    if (stateIn_) for (size_t i = 0; i < stateSize_; ++i) stateIn_[i] = std::numeric_limits<float>::quiet_NaN();
}

void DpdfnetEnhancer::processHop(const float* in, float* out, bool forceFallback) noexcept {
    // 1) sliding analysis buffer (non-finite input samples are replaced by silence)
    std::memmove(inBuf_.data(), inBuf_.data() + kHop, size_t(kFft - kHop) * sizeof(float));
    for (int i = 0; i < kHop; ++i) inBuf_[size_t(kFft - kHop + i)] = std::isfinite(in[i]) ? in[i] : 0.0f;

    // 2) windowed real FFT -> numpy rfft convention (vDSP forward is 2x DFT)
    vDSP_vmul(inBuf_.data(), 1, window_.data(), 1, frame_.data(), 1, kFft);
    DSPSplitComplex sc{splitRe_.data(), splitIm_.data()};
    vDSP_ctoz(reinterpret_cast<const DSPComplex*>(frame_.data()), 2, &sc, 1, kFft / 2);
    vDSP_DFT_Execute(fwd_, splitRe_.data(), splitIm_.data(), outRe_.data(), outIm_.data());
    float* cur = specHistory_.data() + size_t(histPos_) * kBins * 2;
    cur[0] = 0.5f * outRe_[0]; cur[1] = 0.0f;
    cur[2 * (kBins - 1)] = 0.5f * outIm_[0]; cur[2 * (kBins - 1) + 1] = 0.0f;
    for (int k = 1; k < kBins - 1; ++k) { cur[2 * k] = 0.5f * outRe_[size_t(k)]; cur[2 * k + 1] = 0.5f * outIm_[size_t(k)]; }
    // the spectrum aligned with the model's output: kModelDelayFrames frames ago
    const int alignedPos = (histPos_ + 1) % (kModelDelayFrames + 1);
    const float* aligned = specHistory_.data() + size_t(alignedPos) * kBins * 2;
    histPos_ = alignedPos;

    // 3) model inference (unless forced into fallback)
    bool modelOk = false;
    if (loaded_ && !forceFallback) {
        if (lastForced_) {               // model missed hops: its state is stale
            resetModelState();
            warmup_ = kWarmupHops;
            gain_ = 0.0f;
        }
        std::memcpy(specIn_, cur, size_t(kBins * 2) * sizeof(float));
        graph_.run();
        float sum = 0.0f, peak = 0.0f;
        vDSP_sve(specOut_, 1, &sum, vDSP_Length(kBins * 2));
        vDSP_maxmgv(specOut_, 1, &peak, vDSP_Length(kBins * 2));
        float stateSum = 0.0f;
        vDSP_sve(stateOut_, 1, &stateSum, vDSP_Length(stateSize_));
        modelOk = std::isfinite(sum) && std::isfinite(stateSum) && peak < 1.0e6f;
        if (modelOk) {
            std::memcpy(stateIn_, stateOut_, stateSize_ * sizeof(float));
        } else {
            failures_.fetch_add(1, std::memory_order_relaxed);
            resetModelState();
            warmup_ = kWarmupHops;
            gain_ = 0.0f;
        }
    }
    lastForced_ = forceFallback || !loaded_;

    // 4) model share: hold off during warm-up, then ramp back in per hop
    if (!modelOk) {
        gain_ = 0.0f;
    } else if (warmup_ > 0) {
        --warmup_;
        gain_ = 0.0f;
    } else {
        gain_ = std::min(1.0f, gain_ + 1.0f / float(kRampHops));
    }
    const float g = gain_, gd = 1.0f - gain_;
    if (g >= 1.0f) {
        std::memcpy(mixSpec_.data(), specOut_, size_t(kBins * 2) * sizeof(float));
    } else if (g <= 0.0f) {
        std::memcpy(mixSpec_.data(), aligned, size_t(kBins * 2) * sizeof(float));
    } else {
        for (int i = 0; i < kBins * 2; ++i) mixSpec_[size_t(i)] = g * specOut_[i] + gd * aligned[i];
    }

    // 5) inverse FFT (numpy irfft convention: vDSP inverse returns N*x), window, overlap-add
    outRe_[0] = mixSpec_[0];
    outIm_[0] = mixSpec_[2 * (kBins - 1)];
    for (int k = 1; k < kBins - 1; ++k) { outRe_[size_t(k)] = mixSpec_[size_t(2 * k)]; outIm_[size_t(k)] = mixSpec_[size_t(2 * k + 1)]; }
    vDSP_DFT_Execute(inv_, outRe_.data(), outIm_.data(), splitRe_.data(), splitIm_.data());
    DSPSplitComplex so{splitRe_.data(), splitIm_.data()};
    vDSP_ztoc(&so, 1, reinterpret_cast<DSPComplex*>(frame_.data()), 2, kFft / 2);
    const float scale = 1.0f / float(kFft);
    vDSP_vsmul(frame_.data(), 1, &scale, frame_.data(), 1, kFft);
    vDSP_vmul(frame_.data(), 1, window_.data(), 1, frame_.data(), 1, kFft);

    std::memmove(ola_.data(), ola_.data() + kHop, size_t(kFft - kHop) * sizeof(float));
    std::fill(ola_.begin() + (kFft - kHop), ola_.end(), 0.0f);
    vDSP_vadd(ola_.data(), 1, frame_.data(), 1, ola_.data(), 1, kFft);
    std::memcpy(out, ola_.data(), size_t(kHop) * sizeof(float));
}

} // namespace nf
