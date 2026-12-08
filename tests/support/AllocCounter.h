#pragma once
// Counts heap allocations (malloc/calloc/realloc/posix_memalign/aligned_alloc and thus
// operator new) made by ANY thread while armed. Implemented with dyld interposing in a
// shared library so it also sees allocations made inside system frameworks.
#include <cstdint>

namespace nf::alloc {
void arm();
int64_t disarm();   // returns allocations seen since arm()
}
