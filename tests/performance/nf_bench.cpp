// Neural Focus performance benchmark and soak test.
//
//   nf_bench --model M.nfm --speech S.wav --json out.json            (inference + callback benchmarks)
//   nf_bench --model M.nfm --speech S.wav --soak 60 [--stress] --json out.json
//
// All numbers are measured on this machine; nothing is estimated.
#include "AllocCounter.h"
#include "WavFile.h"
#include "audio/AudioEngine.h"
#include "inference/DpdfnetEnhancer.h"
#include "inference/ModelLoader.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

double ticksToMs() {
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    return double(tb.numer) / double(tb.denom) / 1e6;
}

size_t rssBytes() {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count);
    return size_t(info.resident_size);
}

double cpuSeconds() {
    thread_basic_info_data_t ti{};
    mach_msg_type_number_t c = THREAD_BASIC_INFO_COUNT;
    thread_info(mach_thread_self(), THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&ti), &c);
    return double(ti.user_time.seconds + ti.system_time.seconds) + double(ti.user_time.microseconds + ti.system_time.microseconds) / 1e6;
}

struct Stats {
    double mean = 0, median = 0, p95 = 0, p99 = 0, p999 = 0, max = 0;
    size_t n = 0;
};

Stats summarize(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.n = v.size();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    auto q = [&](double p) { return v[std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5))]; };
    s.median = q(0.5); s.p95 = q(0.95); s.p99 = q(0.99); s.p999 = q(0.999); s.max = v.back();
    return s;
}

std::string json(const Stats& s) {
    std::ostringstream o;
    o.precision(4);
    o << std::fixed << "{\"n\": " << s.n << ", \"mean_ms\": " << s.mean << ", \"median_ms\": " << s.median << ", \"p95_ms\": " << s.p95
      << ", \"p99_ms\": " << s.p99 << ", \"p999_ms\": " << s.p999 << ", \"max_ms\": " << s.max << "}";
    return o.str();
}

void makeRealtimeThread(double periodMs, double computeMs) {
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    const double msToAbs = 1e6 * double(tb.denom) / double(tb.numer);
    thread_time_constraint_policy_data_t pol{uint32_t(periodMs * msToAbs), uint32_t(computeMs * msToAbs), uint32_t(periodMs * msToAbs), 1};
    thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY, reinterpret_cast<thread_policy_t>(&pol), THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}

} // namespace

int main(int argc, char** argv) {
    std::string modelPath, speechPath, jsonPath;
    double soakMinutes = 0;
    bool stress = false;
    int hops = 20000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (a == "--speech" && i + 1 < argc) speechPath = argv[++i];
        else if (a == "--json" && i + 1 < argc) jsonPath = argv[++i];
        else if (a == "--soak" && i + 1 < argc) soakMinutes = std::stod(argv[++i]);
        else if (a == "--hops" && i + 1 < argc) hops = std::stoi(argv[++i]);
        else if (a == "--stress") stress = true;
    }
    if (modelPath.empty() || speechPath.empty()) {
        std::fprintf(stderr, "usage: nf_bench --model M.nfm --speech S.wav [--json out.json] [--soak MINUTES [--stress]]\n");
        return 2;
    }
    std::string err;
    nf::Wav speech;
    if (!nf::readWav(speechPath, speech, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const auto& sp = speech.data[0];
    std::vector<uint8_t> bytes;
    if (!nf::readVerifiedFile(modelPath, "", bytes, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double t2ms = ticksToMs();
    std::ostringstream out;
    out << "{\n  \"machine\": \"" << [] { char b[256] = {}; size_t n = sizeof b; sysctlbyname("machdep.cpu.brand_string", b, &n, nullptr, 0); return std::string(b); }() << "\",\n";

    if (soakMinutes <= 0) {
        // ---------------------------------------------------------- memory + init time
        const size_t rss0 = rssBytes();
        const auto t0 = std::chrono::steady_clock::now();
        nf::DpdfnetEnhancer model;
        if (!model.load(bytes.data(), bytes.size(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const double initMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const size_t rss1 = rssBytes();

        // ---------------------------------------------------------- raw hop inference
        // (a) default thread (scheduled like a normal high-QoS thread, P-cores)
        // (b) Mach time-constraint thread WITHOUT an audio workgroup: macOS may place it on
        //     efficiency cores, so this is a pessimistic bound for hosts that do the same.
        std::vector<float> y(480);
        auto measureHops = [&](int count, int64_t& allocsOut, double& cpuOut) {
            std::vector<double> v;
            v.reserve(size_t(count));
            for (int h = 0; h < 200; ++h) model.processHop(sp.data() + (size_t(h) * 480) % (sp.size() - 480), y.data(), false);
            nf::alloc::arm();
            const double c0 = cpuSeconds();
            for (int h = 0; h < count; ++h) {
                const size_t off = (size_t(h) * 480) % (sp.size() - 480);
                const uint64_t a = mach_absolute_time();
                model.processHop(sp.data() + off, y.data(), false);
                v.push_back(double(mach_absolute_time() - a) * t2ms);
            }
            cpuOut = cpuSeconds() - c0;
            allocsOut = nf::alloc::disarm();
            return summarize(v);
        };
        int64_t allocs = 0, allocsRt = 0;
        double cpuDefault = 0, cpuRt = 0;
        const auto hs = measureHops(hops, allocs, cpuDefault);
        std::printf("hop inference (default thread): mean %.3f ms, median %.3f, p95 %.3f, p99 %.3f, max %.3f ms; RTF %.4f; allocations %lld\n",
                    hs.mean, hs.median, hs.p95, hs.p99, hs.max, hs.mean / 10.0, (long long) allocs);
        std::thread rtThread([&] {
            makeRealtimeThread(10.0, 5.0);
            const auto rs = measureHops(hops / 3, allocsRt, cpuRt);
            std::printf("hop inference (time-constraint thread, no workgroup): mean %.3f ms, median %.3f, p95 %.3f, p99 %.3f, max %.3f ms; RTF %.4f; allocations %lld\n",
                        rs.mean, rs.median, rs.p95, rs.p99, rs.max, rs.mean / 10.0, (long long) allocsRt);
            out << "  \"hop_inference_time_constraint_thread\": " << json(rs) << ",\n";
        });
        rtThread.join();
        const double cpu0 = 0, cpu1 = cpuDefault;

        // ---------------------------------------------------------- engine callbacks at 48 kHz
        out << "  \"model_init_ms\": " << initMs << ",\n";
        out << "  \"rss_model_bytes\": " << (rss1 - rss0) << ",\n";
        out << "  \"hop_inference\": " << json(hs) << ",\n";
        out << "  \"hop_real_time_factor\": " << hs.mean / 10.0 << ",\n";
        out << "  \"hop_cpu_seconds_per_audio_second\": " << (cpu1 - cpu0) / (double(hops) * 0.01) << ",\n";
        out << "  \"allocations_during_inference\": " << allocs << ",\n";
        out << "  \"callbacks\": {";
        bool first = true;
        for (double sr : {48000.0, 96000.0, 44100.0}) {
            for (int block : {64, 128, 256, 480, 512, 1024}) {
                nf::AudioEngine eng;
                eng.prepare(sr, 2, &model);
                eng.setOverloadProtection(false);
                std::vector<float> L(static_cast<size_t>(block)), R(static_cast<size_t>(block));
                std::vector<double> cb;
                const size_t total = size_t(sr * 20);
                const double cpuA = cpuSeconds();
                for (size_t pos = 0; pos < total; pos += size_t(block)) {
                    for (int i = 0; i < block; ++i) { L[size_t(i)] = sp[(pos + size_t(i)) % sp.size()]; R[size_t(i)] = L[size_t(i)]; }
                    float* p[2] = {L.data(), R.data()};
                    const uint64_t a = mach_absolute_time();
                    eng.process(p, 2, block, 0.75f, false);
                    cb.push_back(double(mach_absolute_time() - a) * t2ms);
                }
                const double cpuB = cpuSeconds();
                const auto cs = summarize(cb);
                const double periodMs = 1000.0 * block / sr;
                const double cpuPct = 100.0 * (cpuB - cpuA) / (double(total) / sr);
                std::printf("  %6.0f Hz block %4d: callback mean %.3f ms, p99 %.3f, max %.3f (period %.2f ms), CPU %.2f %% of one core, latency %d samples (%.2f ms)\n",
                            sr, block, cs.mean, cs.p99, cs.max, periodMs, cpuPct, eng.latencySamples(), 1000.0 * eng.latencySamples() / sr);
                out << (first ? "\n" : ",\n") << "    \"" << int(sr) << "_" << block << "\": {\"callback\": " << json(cs) << ", \"period_ms\": " << periodMs
                    << ", \"cpu_percent_one_core\": " << cpuPct << ", \"latency_samples\": " << eng.latencySamples()
                    << ", \"latency_ms\": " << 1000.0 * eng.latencySamples() / sr << ", \"fifo_prefill\": " << eng.fifoPrefill()
                    << ", \"underruns\": " << eng.stats().underruns.load() << ", \"overruns\": " << eng.stats().overruns.load() << "}";
                first = false;
            }
        }
        out << "\n  },\n";
        out << "  \"rss_total_bytes\": " << rssBytes() << "\n}\n";
    } else {
        // ---------------------------------------------------------- real-time paced soak
        nf::DpdfnetEnhancer model;
        if (!model.load(bytes.data(), bytes.size(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        nf::AudioEngine eng;
        eng.prepare(48000.0, 2, &model);
        std::atomic<bool> stop{false};
        std::vector<std::thread> hogs;
        if (stress) {
            const unsigned n = std::thread::hardware_concurrency();
            for (unsigned t = 0; t < n; ++t)
                hogs.emplace_back([&stop, t] {
                    volatile double acc = 0;
                    std::vector<char> mem;
                    size_t k = 0;
                    while (!stop.load(std::memory_order_relaxed)) {
                        for (int i = 0; i < 100000; ++i) acc = acc + std::sqrt(double(i + int(t)));
                        if (t % 4 == 0) { mem.assign(size_t(64 << 20) + (k++ % 7) * (1 << 20), char(k)); }   // memory churn
                    }
                });
        }
        const int block = 512;
        const double periodMs = 1000.0 * block / 48000.0;
        makeRealtimeThread(periodMs, periodMs * 0.5);
        std::vector<float> L(block), R(block);
        // pre-touched so the benchmark's own bookkeeping does not show up as RSS growth
        std::vector<double> cb(size_t(soakMinutes * 60 * 48000 / block) + 10, 0.0);
        size_t ncb = 0;
        std::vector<std::pair<double, size_t>> rssTrace;
        size_t pos = 0, misses = 0;
        const size_t total = size_t(soakMinutes * 60 * 48000);
        auto next = std::chrono::steady_clock::now();
        const auto start = next;
        const size_t rssStart = rssBytes();
        while (pos < total) {
            for (int i = 0; i < block; ++i) { L[size_t(i)] = sp[(pos + size_t(i)) % sp.size()]; R[size_t(i)] = L[size_t(i)]; }
            float* p[2] = {L.data(), R.data()};
            const uint64_t a = mach_absolute_time();
            eng.process(p, 2, block, 0.75f, false);
            const double ms = double(mach_absolute_time() - a) * t2ms;
            if (ncb < cb.size()) cb[ncb++] = ms;
            if (ms > periodMs) ++misses;
            pos += size_t(block);
            if ((pos / size_t(block)) % size_t(48000 * 30 / block) == 0) {
                rssTrace.emplace_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), rssBytes());
                std::printf("  t=%6.0f s rss=%.1f MB hops=%llu maxHop=%.2f ms misses=%zu\n", rssTrace.back().first, double(rssTrace.back().second) / 1e6,
                            (unsigned long long) eng.stats().hops.load(), double(eng.stats().maxHopMs.load()), misses);
                std::fflush(stdout);
            }
            next += std::chrono::microseconds(int64_t(periodMs * 1000.0));
            std::this_thread::sleep_until(next);
        }
        stop = true;
        for (auto& t : hogs) t.join();
        cb.resize(ncb);
        const auto cs = summarize(cb);
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("soak %.1f min%s: callback mean %.3f p99 %.3f p99.9 %.3f max %.3f ms, deadline misses %zu, rss %.1f -> %.1f MB\n",
                    soakMinutes, stress ? " (stress)" : "", cs.mean, cs.p99, cs.p999, cs.max, misses, double(rssStart) / 1e6, double(rssBytes()) / 1e6);
        out << "  \"soak_minutes\": " << soakMinutes << ",\n  \"stress\": " << (stress ? "true" : "false") << ",\n  \"wall_seconds\": " << wall
            << ",\n  \"block\": " << block << ",\n  \"period_ms\": " << periodMs << ",\n  \"callback\": " << json(cs)
            << ",\n  \"deadline_misses\": " << misses << ",\n  \"hops\": " << eng.stats().hops.load() << ",\n  \"max_hop_ms\": " << eng.stats().maxHopMs.load()
            << ",\n  \"underruns\": " << eng.stats().underruns.load() << ",\n  \"overruns\": " << eng.stats().overruns.load()
            << ",\n  \"overload_fallbacks\": " << eng.stats().overloads.load() << ",\n  \"model_faults\": " << model.failureCount()
            << ",\n  \"non_finite\": " << eng.stats().nonFinite.load() << ",\n  \"latency_samples\": " << eng.latencySamples()
            << ",\n  \"rss_start_bytes\": " << rssStart << ",\n  \"rss_end_bytes\": " << rssBytes() << ",\n  \"rss_trace\": [";
        for (size_t i = 0; i < rssTrace.size(); ++i) out << (i ? ", " : "") << "[" << rssTrace[i].first << ", " << rssTrace[i].second << "]";
        out << "]\n}\n";
    }
    if (!jsonPath.empty()) std::ofstream(jsonPath) << out.str();
    return 0;
}
