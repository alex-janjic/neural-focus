#pragma once
// Locates and integrity-checks the bundled model. Not real-time safe (file I/O).
#include <cstdint>
#include <string>
#include <vector>

namespace nf {

// Directory containing this binary's bundle resources, i.e. for
// ".../Neural Focus.component/Contents/MacOS/Neural Focus" -> ".../Contents/Resources".
// Resolved via dladdr on this image, so it works wherever the bundle is installed.
std::string bundleResourcesDirectory();

// Reads `path` and verifies its SHA-256 (hex) when `expectedSha256` is non-empty.
bool readVerifiedFile(const std::string& path, const std::string& expectedSha256,
                      std::vector<uint8_t>& bytes, std::string& error);

std::string sha256Hex(const void* data, size_t size);

} // namespace nf
