#pragma once
// Minimal WAV reader/writer (PCM16/24/32 and float32), test & tool use only.
#include <string>
#include <vector>

namespace nf {

struct Wav {
    int sampleRate = 48000;
    int channels = 1;
    std::vector<std::vector<float>> data;   // [channel][sample]
    size_t frames() const { return data.empty() ? 0 : data[0].size(); }
};

bool readWav(const std::string& path, Wav& out, std::string& error);
bool writeWav(const std::string& path, const Wav& wav);   // float32

} // namespace nf
