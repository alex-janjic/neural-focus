#include "WavFile.h"

#include <cstdint>
#include <cstring>
#include <fstream>

namespace nf {

namespace {
template <typename T> T rd(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }
template <typename T> void wr(std::ofstream& f, T v) { f.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
}

bool readWav(const std::string& path, Wav& out, std::string& error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "cannot open " + path; return false; }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 12 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4)) { error = "not a WAV file"; return false; }
    size_t p = 12;
    int fmt = 0, ch = 0, bits = 0, sr = 0;
    const uint8_t* dataPtr = nullptr;
    size_t dataLen = 0;
    while (p + 8 <= b.size()) {
        const uint32_t len = rd<uint32_t>(&b[p + 4]);
        if (p + 8 + len > b.size()) { dataLen = b.size() - p - 8; }
        if (!std::memcmp(&b[p], "fmt ", 4)) {
            fmt = rd<uint16_t>(&b[p + 8]); ch = rd<uint16_t>(&b[p + 10]); sr = int(rd<uint32_t>(&b[p + 12])); bits = rd<uint16_t>(&b[p + 22]);
            if (fmt == 0xFFFE && len >= 26) fmt = rd<uint16_t>(&b[p + 32]);
        } else if (!std::memcmp(&b[p], "data", 4)) {
            dataPtr = &b[p + 8];
            dataLen = std::min<size_t>(len, b.size() - p - 8);
            break;
        }
        p += 8 + len + (len & 1);
    }
    if (!dataPtr || ch <= 0 || sr <= 0) { error = "malformed WAV"; return false; }
    const int bps = bits / 8;
    const size_t frames = dataLen / size_t(bps * ch);
    out.sampleRate = sr; out.channels = ch;
    out.data.assign(size_t(ch), std::vector<float>(frames));
    for (size_t i = 0; i < frames; ++i)
        for (int c = 0; c < ch; ++c) {
            const uint8_t* s = dataPtr + (i * size_t(ch) + size_t(c)) * size_t(bps);
            float v = 0;
            if (fmt == 3 && bits == 32) v = rd<float>(s);
            else if (fmt == 1 && bits == 16) v = float(rd<int16_t>(s)) / 32768.0f;
            else if (fmt == 1 && bits == 24) { int32_t x = (s[0] | (s[1] << 8) | (s[2] << 16)); if (x & 0x800000) x |= ~0xFFFFFF; v = float(x) / 8388608.0f; }
            else if (fmt == 1 && bits == 32) v = float(rd<int32_t>(s)) / 2147483648.0f;
            else { error = "unsupported WAV sample format"; return false; }
            out.data[size_t(c)][i] = v;
        }
    return true;
}

bool writeWav(const std::string& path, const Wav& w) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t frames = uint32_t(w.frames()), ch = uint32_t(w.channels);
    const uint32_t dataLen = frames * ch * 4;
    f.write("RIFF", 4); wr<uint32_t>(f, 36 + dataLen); f.write("WAVE", 4);
    f.write("fmt ", 4); wr<uint32_t>(f, 16); wr<uint16_t>(f, 3); wr<uint16_t>(f, uint16_t(ch));
    wr<uint32_t>(f, uint32_t(w.sampleRate)); wr<uint32_t>(f, uint32_t(w.sampleRate) * ch * 4); wr<uint16_t>(f, uint16_t(ch * 4)); wr<uint16_t>(f, 32);
    f.write("data", 4); wr<uint32_t>(f, dataLen);
    for (uint32_t i = 0; i < frames; ++i)
        for (uint32_t c = 0; c < ch; ++c) wr<float>(f, w.data[c][i]);
    return bool(f);
}

} // namespace nf
