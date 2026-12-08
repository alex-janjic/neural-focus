#pragma once
// Bounded, wait-free single-producer / single-consumer ring buffer.
// All storage is allocated in reset(); push/pop never allocate or block.
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>

namespace nf {

template <typename T>
class SpscRingBuffer {
public:
    SpscRingBuffer() = default;
    explicit SpscRingBuffer(size_t capacity) { reset(capacity); }

    // Not thread-safe: call only while neither producer nor consumer runs.
    void reset(size_t capacity) {
        size_t cap = 1;
        while (cap < capacity + 1) cap <<= 1;   // one slot kept free
        buffer_.assign(cap, T{});
        mask_ = cap - 1;
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }

    // Not thread-safe: discards content while both sides are quiescent.
    void clear() {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }

    size_t capacity() const { return buffer_.empty() ? 0 : mask_; }

    // Consumer side view of readable items.
    size_t readAvailable() const {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_relaxed);
        return (h - t) & mask_;
    }

    // Producer side view of writable slots.
    size_t writeAvailable() const {
        const size_t h = head_.load(std::memory_order_relaxed);
        const size_t t = tail_.load(std::memory_order_acquire);
        return mask_ - ((h - t) & mask_);
    }

    // Producer: writes up to n items, returns number written (never blocks).
    size_t push(const T* data, size_t n) {
        const size_t h = head_.load(std::memory_order_relaxed);
        const size_t t = tail_.load(std::memory_order_acquire);
        const size_t free = mask_ - ((h - t) & mask_);
        n = std::min(n, free);
        const size_t first = std::min(n, buffer_.size() - (h & mask_));
        std::copy(data, data + first, buffer_.data() + (h & mask_));
        std::copy(data + first, data + n, buffer_.data());
        head_.store((h + n) & mask_, std::memory_order_release);
        return n;
    }

    bool push(const T& v) { return push(&v, 1) == 1; }

    // Consumer: reads up to n items, returns number read (never blocks).
    size_t pop(T* out, size_t n) {
        const size_t n2 = peek(out, n);
        discard(n2);
        return n2;
    }

    bool pop(T& v) { return pop(&v, 1) == 1; }

    // Consumer: copies up to n items without consuming them.
    size_t peek(T* out, size_t n) const {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_relaxed);
        n = std::min(n, (h - t) & mask_);
        const size_t first = std::min(n, buffer_.size() - (t & mask_));
        std::copy(buffer_.data() + (t & mask_), buffer_.data() + (t & mask_) + first, out);
        std::copy(buffer_.data(), buffer_.data() + (n - first), out + first);
        return n;
    }

    // Consumer: drops up to n items.
    size_t discard(size_t n) {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_relaxed);
        n = std::min(n, (h - t) & mask_);
        tail_.store((t + n) & mask_, std::memory_order_release);
        return n;
    }

private:
    std::vector<T> buffer_;
    size_t mask_ = 0;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};

} // namespace nf
