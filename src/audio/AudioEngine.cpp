#include "AudioEngine.h"

#include <mach/mach_time.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nf {

namespace {
constexpr float kOutputClamp = 8.0f;            // +18 dBFS hard safety ceiling
constexpr double kOverloadHopFraction = 0.5;    // hop inference > 50 % of real time = overload
constexpr int kOverloadStreak = 3;
constexpr double kOverloadHoldSeconds = 2.0;
inline float sq(float x) { return x * x; }
} // namespace

float AudioEngine::dryShareForStrength(float s) noexcept {
    s = std::clamp(s, 0.0f, 1.0f);
    const float s2 = s * s;
    return std::pow(10.0f, -36.0f * s / 20.0f) * (1.0f - s2 * s2);
}

bool AudioEngine::prepare(double sampleRate, int numChannels, HopProcessor* model) {
    model_ = model;
    sampleRate_ = sampleRate;
    sampleRateAtomic_.store(sampleRate, std::memory_order_relaxed);
    numChannels_ = std::clamp(numChannels, 1, kMaxChannels);
    if (numChannels < 1 || numChannels > kMaxChannels || model == nullptr) return false;
    if (!rs_.configure(sampleRate)) return false;

    const double modelLatHost = double(model->hopLatencySamples()) * sampleRate / 48000.0;
    if (std::fabs(modelLatHost - std::round(modelLatHost)) > 1e-9) return false;

    prefill_ = computePrefill();
    latency_ = rs_.roundTripLatencyHostSamples() + int(std::lround(modelLatHost)) + prefill_;

    mono_.assign(kChunk, 0.0f);
    modelIn_.assign(rs_.toModel().maxOutputFor(kChunk) + 8, 0.0f);
    hopIn_.assign(HopProcessor::kHop, 0.0f);
    hopOut_.assign(HopProcessor::kHop, 0.0f);
    hostOut_.assign(rs_.toHost().maxOutputFor(HopProcessor::kHop) + 8, 0.0f);
    wet_.assign(kChunk, 0.0f);
    wetRing_.reset(size_t(prefill_) + hostOut_.size() * 2 + kChunk * 4);
    for (int c = 0; c < kMaxChannels; ++c) {
        dry_[c].setDelay(latency_, kChunk);
        routeDelay_[c].setDelay(latency_, kChunk);
        dryOut_[c].assign(kChunk, 0.0f);
    }

    const double sr = sampleRate;
    strengthCoef_ = float(std::exp(-1.0 / (0.03 * sr)));     // 30 ms parameter smoothing
    routeCoef_ = float(std::exp(-1.0 / (0.02 * sr)));        // 20 ms channel-routing smoothing
    bypassStep_ = float(1.0 / (0.02 * sr));                   // 20 ms bypass cross-fade
    meterCoef_ = std::exp(-double(kChunk) / (0.3 * sr));      // 300 ms energy smoothing
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    ticksToMs_ = double(tb.numer) / double(tb.denom) / 1.0e6;
    reset();
    return true;
}

int AudioEngine::computePrefill() {
    // Exact worst-case FIFO shortage for block size 1 (the finest possible host granularity,
    // which bounds every other block pattern): simulate the converters' sample counts.
    ResamplerPair sim = rs_;
    sim.reset();
    std::vector<float> one(1, 0.0f), tmp(sim.toModel().maxOutputFor(1) + 4), hop(HopProcessor::kHop, 0.0f),
        back(sim.toHost().maxOutputFor(HopProcessor::kHop) + 4);
    long produced = 0, maxShort = 0;
    int fill = 0;
    const long n = long(sampleRate_) * 2;
    for (long k = 1; k <= n; ++k) {
        size_t m = sim.isIdentity() ? 1 : sim.toModel().process(one.data(), 1, tmp.data(), tmp.size());
        fill += int(m);
        while (fill >= HopProcessor::kHop) {
            fill -= HopProcessor::kHop;
            produced += long(sim.isIdentity() ? HopProcessor::kHop : sim.toHost().process(hop.data(), hop.size(), back.data(), back.size()));
        }
        maxShort = std::max(maxShort, k - produced);
    }
    return int(maxShort);
}

void AudioEngine::reset() noexcept {
    rs_.reset();
    hopFill_ = 0;
    wetRing_.clear();
    for (int i = 0; i < prefill_; ++i) wetRing_.push(0.0f);
    for (auto& d : dry_) d.reset();
    for (int c = 0; c < kMaxChannels; ++c) {
        // prime the routing delay with the initial (steady-state) gain
        routeDelay_[c].reset();
        float one[kChunk], tmp[kChunk];
        std::fill(one, one + kChunk, 1.0f);
        for (int k = 0; k < latency_; k += kChunk) routeDelay_[c].process(one, tmp, size_t(std::min(kChunk, latency_ - k)));
    }
    if (model_) model_->reset();
    eL_ = eR_ = cLR_ = 0.0;
    w_[0] = wTarget_[0] = numChannels_ == 1 ? 1.0f : 0.5f;
    w_[1] = wTarget_[1] = numChannels_ == 1 ? 0.0f : 0.5f;
    s_[0] = sTarget_[0] = 1.0f;
    s_[1] = sTarget_[1] = 1.0f;
    firstBlock_ = true;
    overloadStreak_ = 0;
    fallbackSamplesLeft_ = 0;
    meterIn_ = meterOut_ = meterDry_ = 0.0;
}

void AudioEngine::pushWet(const float* x, size_t n) noexcept {
    if (wetRing_.push(x, n) < n) stats_.overruns.fetch_add(1, std::memory_order_relaxed);   // impossible by design
}

size_t AudioEngine::popWet(float* x, size_t n) noexcept { return wetRing_.pop(x, n); }

void AudioEngine::updateChannelWeights(const float* const* ch, int numCh, int n) noexcept {
    if (numCh < 2) return;
    double l = 0, r = 0, c = 0;
    for (int i = 0; i < n; ++i) { l += double(sq(ch[0][i])); r += double(sq(ch[1][i])); c += double(ch[0][i]) * double(ch[1][i]); }
    const double a = std::exp(-double(n) / (0.4 * sampleRate_));     // ~0.4 s analysis window
    eL_ = a * eL_ + (1 - a) * l / n;
    eR_ = a * eR_ + (1 - a) * r / n;
    cLR_ = a * cLR_ + (1 - a) * c / n;
    const double floor = 1e-10;                                        // -100 dBFS: keep previous decision
    if (eL_ < floor && eR_ < floor) return;
    const double ratio = 1e-3;                                         // 30 dB
    if (eR_ < eL_ * ratio) { wTarget_[0] = 1; wTarget_[1] = 0; sTarget_[0] = 1; sTarget_[1] = 0; }
    else if (eL_ < eR_ * ratio) { wTarget_[0] = 0; wTarget_[1] = 1; sTarget_[0] = 0; sTarget_[1] = 1; }
    else {
        const double corr = cLR_ / std::sqrt(eL_ * eR_ + 1e-30);
        if (corr < -0.5) { wTarget_[0] = 0.5f; wTarget_[1] = -0.5f; sTarget_[0] = 1; sTarget_[1] = -1; }
        else if (corr > -0.2) { wTarget_[0] = 0.5f; wTarget_[1] = 0.5f; sTarget_[0] = 1; sTarget_[1] = 1; }
        // between -0.5 and -0.2: hysteresis, keep the current routing
    }
}

void AudioEngine::process(float* const* channels, int numChannels, int numSamples, float strength, bool bypassed) noexcept {
    if (numSamples <= 0) return;
    numChannels = std::clamp(numChannels, 1, numChannels_);
    {
        int mn = stats_.minBlock.load(std::memory_order_relaxed), mx = stats_.maxBlock.load(std::memory_order_relaxed);
        if (numSamples < mn) stats_.minBlock.store(numSamples, std::memory_order_relaxed);
        if (numSamples > mx) stats_.maxBlock.store(numSamples, std::memory_order_relaxed);
    }
    strengthTarget_ = std::isfinite(strength) ? std::clamp(strength, 0.0f, 1.0f) : strengthTarget_;
    if (firstBlock_) {
        strengthSmoothed_ = strengthTarget_;
        bypassGain_ = bypassed ? 1.0f : 0.0f;
        firstBlock_ = false;
    }
    float* ptrs[kMaxChannels];
    for (int off = 0; off < numSamples; off += kChunk) {
        const int n = std::min(kChunk, numSamples - off);
        for (int c = 0; c < numChannels; ++c) ptrs[c] = channels[c] + off;
        processChunk(ptrs, numChannels, n, bypassed);
    }
}

void AudioEngine::processChunk(float* const* ch, int numCh, int n, bool bypassed) noexcept {
    // ---- input sanitising + metering
    float inPeak = 0.0f;
    double inE = 0.0;
    for (int c = 0; c < numCh; ++c)
        for (int i = 0; i < n; ++i) {
            float& x = ch[c][i];
            if (!std::isfinite(x)) { x = 0.0f; stats_.nonFinite.fetch_add(1, std::memory_order_relaxed); }
            inPeak = std::max(inPeak, std::fabs(x));
            inE += double(sq(x));
        }

    // ---- channel routing and mono model input
    updateChannelWeights(ch, numCh, n);
    float sBuf[kMaxChannels][kChunk];
    for (int i = 0; i < n; ++i) {
        float m = 0.0f;
        for (int c = 0; c < numCh; ++c) {
            w_[c] = routeCoef_ * w_[c] + (1.0f - routeCoef_) * wTarget_[c];
            s_[c] = routeCoef_ * s_[c] + (1.0f - routeCoef_) * sTarget_[c];
            m += w_[c] * ch[c][i];
            sBuf[c][i] = s_[c];
        }
        mono_[size_t(i)] = numCh == 1 ? ch[0][i] : m;
        if (numCh == 1) sBuf[0][i] = 1.0f;
    }

    // ---- latency-aligned dry path (and routing gains aligned with the wet signal)
    for (int c = 0; c < numCh; ++c) {
        dry_[c].process(ch[c], dryOut_[c].data(), size_t(n));
        routeDelay_[c].process(sBuf[c], sBuf[c], size_t(n));
    }

    // ---- neural path
    const float* toModel = mono_.data();
    size_t m = size_t(n);
    if (!rs_.isIdentity()) {
        m = rs_.toModel().process(mono_.data(), size_t(n), modelIn_.data(), modelIn_.size());
        toModel = modelIn_.data();
    }
    for (size_t i = 0; i < m; ++i) {
        hopIn_[size_t(hopFill_++)] = toModel[i];
        if (hopFill_ == HopProcessor::kHop) {
            hopFill_ = 0;
            const bool force = forceFallbackTest_ || fallbackSamplesLeft_ > 0 || bypassGain_ >= 1.0f;
            const uint64_t t0 = mach_absolute_time();
            model_->processHop(hopIn_.data(), hopOut_.data(), force);
            const double ms = double(mach_absolute_time() - t0) * ticksToMs_;
            stats_.lastHopMs.store(float(ms), std::memory_order_relaxed);
            if (ms > double(stats_.maxHopMs.load(std::memory_order_relaxed))) stats_.maxHopMs.store(float(ms), std::memory_order_relaxed);
            stats_.hops.fetch_add(1, std::memory_order_relaxed);
            if (!force && overloadProtection_ && ms > kOverloadHopFraction * 10.0) {
                if (++overloadStreak_ >= kOverloadStreak) {
                    fallbackSamplesLeft_ = int64_t(kOverloadHoldSeconds * sampleRate_);
                    overloadStreak_ = 0;
                    stats_.overloads.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (!force) {
                overloadStreak_ = 0;
            }
            if (rs_.isIdentity()) {
                pushWet(hopOut_.data(), HopProcessor::kHop);
            } else {
                const size_t k = rs_.toHost().process(hopOut_.data(), HopProcessor::kHop, hostOut_.data(), hostOut_.size());
                pushWet(hostOut_.data(), k);
            }
        }
    }
    if (fallbackSamplesLeft_ > 0) fallbackSamplesLeft_ = std::max<int64_t>(0, fallbackSamplesLeft_ - n);

    const size_t got = popWet(wet_.data(), size_t(n));
    if (got < size_t(n)) {
        // should be unreachable (prefill is the proven worst case); keep audio aligned anyway
        stats_.underruns.fetch_add(1, std::memory_order_relaxed);
        for (size_t i = got; i < size_t(n); ++i) {
            float v = 0.0f;
            for (int c = 0; c < numCh; ++c) v += (numCh == 1 ? 1.0f : w_[c]) * dryOut_[c][i];
            wet_[i] = v;
        }
    }

    // ---- mix: latency-aligned dry/wet, bypass cross-fade, output safety
    float outPeak = 0.0f;
    double outE = 0.0, dryE = 0.0;
    const float bypassTarget = bypassed ? 1.0f : 0.0f;
    for (int i = 0; i < n; ++i) {
        strengthSmoothed_ = strengthCoef_ * strengthSmoothed_ + (1.0f - strengthCoef_) * strengthTarget_;
        const float alpha = dryShareForStrength(strengthSmoothed_);
        if (bypassGain_ < bypassTarget) bypassGain_ = std::min(bypassTarget, bypassGain_ + bypassStep_);
        else if (bypassGain_ > bypassTarget) bypassGain_ = std::max(bypassTarget, bypassGain_ - bypassStep_);
        const float wet = wet_[size_t(i)];
        for (int c = 0; c < numCh; ++c) {
            const float dry = dryOut_[c][size_t(i)];
            float y = alpha * dry + (1.0f - alpha) * sBuf[c][i] * wet;
            y = bypassGain_ * dry + (1.0f - bypassGain_) * y;
            if (!std::isfinite(y)) { y = dry; stats_.nonFinite.fetch_add(1, std::memory_order_relaxed); }
            y = std::clamp(y, -kOutputClamp, kOutputClamp);
            ch[c][i] = y;
            outPeak = std::max(outPeak, std::fabs(y));
            outE += double(sq(y));
            dryE += double(sq(dry));
        }
    }

    // ---- meters (energies per channel-sample)
    const double norm = 1.0 / double(n * numCh);
    meterIn_ = meterCoef_ * meterIn_ + (1 - meterCoef_) * inE * norm;
    meterOut_ = meterCoef_ * meterOut_ + (1 - meterCoef_) * outE * norm;
    meterDry_ = meterCoef_ * meterDry_ + (1 - meterCoef_) * dryE * norm;
    auto peakHold = [](std::atomic<float>& a, float v) {
        const float old = a.load(std::memory_order_relaxed);
        a.store(std::max(v, old * 0.97f), std::memory_order_relaxed);
    };
    peakHold(stats_.inputPeak, inPeak);
    peakHold(stats_.outputPeak, outPeak);
    stats_.inputRms.store(float(std::sqrt(meterIn_)), std::memory_order_relaxed);
    stats_.outputRms.store(float(std::sqrt(meterOut_)), std::memory_order_relaxed);
    const bool valid = meterDry_ > 1e-7 && bypassGain_ <= 0.0f;            // aligned input above -70 dBFS
    stats_.reductionValid.store(valid, std::memory_order_relaxed);
    if (valid) stats_.reductionDb.store(float(10.0 * std::log10(meterDry_ / std::max(meterOut_, 1e-12))), std::memory_order_relaxed);
    stats_.modelActive.store(!bypassed && !model_->inFallback() && fallbackSamplesLeft_ == 0, std::memory_order_relaxed);
}

} // namespace nf
