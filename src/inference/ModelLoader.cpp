#include "ModelLoader.h"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>

#include <cstdio>
#include <fstream>

namespace nf {

std::string bundleResourcesDirectory() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&bundleResourcesDirectory), &info) == 0 || info.dli_fname == nullptr) return {};
    std::string p(info.dli_fname);                         // .../Contents/MacOS/<binary>
    for (int i = 0; i < 2; ++i) {
        const auto slash = p.find_last_of('/');
        if (slash == std::string::npos) return {};
        p.erase(slash);
    }
    return p + "/Resources";
}

std::string sha256Hex(const void* data, size_t size) {
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, CC_LONG(size), md);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) std::snprintf(hex + 2 * i, 3, "%02x", md[i]);
    return std::string(hex, CC_SHA256_DIGEST_LENGTH * 2);
}

bool readVerifiedFile(const std::string& path, const std::string& expectedSha256,
                      std::vector<uint8_t>& bytes, std::string& error) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { error = "model file not found: " + path; return false; }
    const auto n = static_cast<std::streamoff>(f.tellg());
    if (n <= 0 || n > (512 << 20)) { error = "model file has an invalid size"; return false; }
    bytes.resize(size_t(n));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), n)) { error = "model file could not be read"; return false; }
    if (!expectedSha256.empty()) {
        const auto got = sha256Hex(bytes.data(), bytes.size());
        if (got != expectedSha256) { error = "model file is corrupted (checksum mismatch)"; return false; }
    }
    return true;
}

} // namespace nf
