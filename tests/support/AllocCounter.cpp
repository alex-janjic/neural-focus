#include "AllocCounter.h"

#include <atomic>
#include <cstdlib>
#include <malloc/malloc.h>

namespace {
std::atomic<int64_t> gCount{0};
std::atomic<int> gArmed{0};
inline void hit() { if (gArmed.load(std::memory_order_relaxed)) gCount.fetch_add(1, std::memory_order_relaxed); }
}

extern "C" {
static void* nf_malloc(size_t s) { hit(); return malloc(s); }
static void* nf_calloc(size_t a, size_t b) { hit(); return calloc(a, b); }
static void* nf_realloc(void* p, size_t s) { hit(); return realloc(p, s); }
static int nf_posix_memalign(void** p, size_t a, size_t s) { hit(); return posix_memalign(p, a, s); }
static void* nf_aligned_alloc(size_t a, size_t s) { hit(); return aligned_alloc(a, s); }
}

#define NF_INTERPOSE(repl, orig) \
    __attribute__((used)) static struct { const void* r; const void* o; } nf_interpose_##orig \
    __attribute__((section("__DATA,__interpose"))) = {reinterpret_cast<const void*>(&repl), reinterpret_cast<const void*>(&orig)};
NF_INTERPOSE(nf_malloc, malloc)
NF_INTERPOSE(nf_calloc, calloc)
NF_INTERPOSE(nf_realloc, realloc)
NF_INTERPOSE(nf_posix_memalign, posix_memalign)
NF_INTERPOSE(nf_aligned_alloc, aligned_alloc)

namespace nf::alloc {
void arm() { gCount.store(0); gArmed.store(1); }
int64_t disarm() { gArmed.store(0); return gCount.load(); }
}
