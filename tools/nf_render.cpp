// Offline renderer: runs WAV files through the production engine exactly as the plug-in
// does (same AudioEngine, model and parameters), then removes the reported latency.
//
// usage: nf_render [--strength 0..1] [--block N] [--raw] [--model path.nfm] --out-dir DIR in.wav...
#include "WavFile.h"
#include "audio/AudioEngine.h"
#include "inference/DpdfnetEnhancer.h"
#include "inference/ModelLoader.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef NF_DEFAULT_MODEL
#define NF_DEFAULT_MODEL ""
#endif

int main(int argc, char** argv) {
    float strength = 1.0f;
    int block = 512;
    bool raw = false;
    std::string outDir, modelPath;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--strength" && i + 1 < argc) strength = std::stof(argv[++i]);
        else if (a == "--block" && i + 1 < argc) block = std::max(1, std::stoi(argv[++i]));
        else if (a == "--raw") raw = true;
        else if (a == "--out-dir" && i + 1 < argc) outDir = argv[++i];
        else if (a == "--model" && i + 1 < argc) modelPath = argv[++i];
        else files.push_back(a);
    }
    if (outDir.empty() || files.empty()) {
        std::fprintf(stderr, "usage: nf_render [--strength 0..1] [--block N] [--raw] [--model m.nfm] --out-dir DIR in.wav...\n");
        return 2;
    }
    if (modelPath.empty()) {
        modelPath = (std::filesystem::path(argv[0]).parent_path().parent_path().parent_path() / "models/dpdfnet2_48khz_hr.nfm").string();
    }
    std::vector<uint8_t> bytes;
    std::string err;
    if (!nf::readVerifiedFile(modelPath, "", bytes, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::filesystem::create_directories(outDir);
    for (const auto& f : files) {
        nf::Wav w;
        if (!nf::readWav(f, w, err)) { std::fprintf(stderr, "%s: %s\n", f.c_str(), err.c_str()); return 1; }
        if (w.channels > 2) { std::fprintf(stderr, "%s: only mono/stereo supported\n", f.c_str()); return 1; }
        nf::DpdfnetEnhancer model;
        if (!model.load(bytes.data(), bytes.size(), err)) { std::fprintf(stderr, "model: %s\n", err.c_str()); return 1; }
        nf::AudioEngine engine;
        if (!engine.prepare(double(w.sampleRate), w.channels, &model)) { std::fprintf(stderr, "%s: unsupported rate %d\n", f.c_str(), w.sampleRate); return 1; }
        engine.setOverloadProtection(false);     // offline: never trade quality for speed
        const size_t L = raw ? 0 : size_t(engine.latencySamples());
        const size_t n = w.frames();
        for (auto& c : w.data) c.resize(n + L, 0.0f);
        std::vector<float*> p(size_t(w.channels));
        for (size_t pos = 0; pos < n + L; pos += size_t(block)) {
            const int k = int(std::min<size_t>(size_t(block), n + L - pos));
            for (int c = 0; c < w.channels; ++c) p[size_t(c)] = w.data[size_t(c)].data() + pos;
            engine.process(p.data(), w.channels, k, strength, false);
        }
        for (auto& c : w.data) c.erase(c.begin(), c.begin() + long(L));
        const auto out = (std::filesystem::path(outDir) / std::filesystem::path(f).filename()).string();
        if (!nf::writeWav(out, w)) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
    }
    std::printf("rendered %zu file(s) to %s\n", files.size(), outDir.c_str());
    return 0;
}
