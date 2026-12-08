#pragma once
// Fixed integer delay line, allocation-free after setDelay().
#include <cstddef>
#include <vector>
#include <algorithm>

namespace nf {

class DelayLine {
public:
    void setDelay(int delaySamples, int maxBlock) {
        delay_ = std::max(0, delaySamples);
        size_t cap = 1;
        while (cap < size_t(delay_ + maxBlock + 1)) cap <<= 1;
        buf_.assign(cap, 0.0f);
        mask_ = cap - 1;
        write_ = 0;
    }
    void reset() { std::fill(buf_.begin(), buf_.end(), 0.0f); write_ = 0; }
    int delay() const { return delay_; }

    // Writes n input samples and produces the n delayed samples (in may alias out).
    void process(const float* in, float* out, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            buf_[write_ & mask_] = in[i];
            out[i] = buf_[(write_ - size_t(delay_)) & mask_];
            ++write_;
        }
    }

private:
    std::vector<float> buf_;
    size_t mask_ = 0, write_ = 0;
    int delay_ = 0;
};

} // namespace nf
