#include "AllocCounter.h"
#include "TestUtil.h"
#include "inference/Gemm.h"
#include "inference/NeuralGraph.h"

#include <fstream>

using namespace nf;

TEST(Gemm, MatchesNaiveForOddShapes) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1, 1);
    for (int M : {1, 3, 4, 5, 17, 40}) for (int N : {1, 4, 15, 16, 17, 33, 192}) for (int K : {1, 3, 64, 300}) {
        std::vector<float> A(size_t(M * K)), B(size_t(K * N)), C(size_t(M * N)), R(size_t(M * N));
        for (auto& v : A) v = u(rng);
        for (auto& v : B) v = u(rng);
        for (auto& v : C) v = u(rng);
        R = C;
        for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
            double s = 0; for (int k = 0; k < K; ++k) s += double(A[size_t(i * K + k)]) * B[size_t(k * N + j)];
            R[size_t(i * N + j)] += float(s);
        }
        gemm(M, N, K, A.data(), K, B.data(), N, C.data(), N, true);
        for (size_t i = 0; i < C.size(); ++i) ASSERT_NEAR(C[i], R[i], 1e-4 * K) << M << "x" << N << "x" << K;
    }
}

TEST(NeuralGraph, LoadsProductionModel) {
    NeuralGraph g;
    std::string err;
    const auto& b = test::modelBytes();
    ASSERT_TRUE(g.load(b.data(), b.size(), err)) << err;
    EXPECT_EQ(g.metadata().at("sample_rate"), "48000");
    size_t n = 0;
    EXPECT_NE(g.tensor("spec", &n), nullptr);
    EXPECT_EQ(n, 962u);
    EXPECT_NE(g.tensor("state_in", &n), nullptr);
    EXPECT_EQ(n, 56436u);
}

TEST(NeuralGraph, RunIsAllocationFreeAndDeterministic) {
    NeuralGraph a, b;
    std::string err;
    const auto& bytes = test::modelBytes();
    ASSERT_TRUE(a.load(bytes.data(), bytes.size(), err));
    ASSERT_TRUE(b.load(bytes.data(), bytes.size(), err));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    for (auto* g : {&a, &b}) {
        size_t n; float* s = g->tensor("spec", &n);
        std::mt19937 r2(11);
        for (size_t i = 0; i < n; ++i) s[i] = nd(r2);
    }
    alloc::arm();
    for (int i = 0; i < 50; ++i) a.run();
    const auto allocs = alloc::disarm();
    EXPECT_EQ(allocs, 0) << "NeuralGraph::run() must not allocate";
    for (int i = 0; i < 50; ++i) b.run();
    size_t n;
    const float* oa = a.tensor("spec_e", &n);
    const float* ob = b.tensor("spec_e", &n);
    for (size_t i = 0; i < n; ++i) ASSERT_EQ(oa[i], ob[i]);
}

TEST(NeuralGraph, RejectsMissingFile) {
    NeuralGraph g;
    std::string err;
    EXPECT_FALSE(g.loadFile("/nonexistent/model.nfm", err));
    EXPECT_FALSE(err.empty());
    std::vector<uint8_t> bytes;
    EXPECT_FALSE(readVerifiedFile("/nonexistent/model.nfm", "", bytes, err));
}

TEST(NeuralGraph, RejectsCorruptedImagesWithoutCrashing) {
    const auto& good = test::modelBytes();
    std::mt19937 rng(5);
    // truncations at many offsets
    for (size_t cut : {size_t(0), size_t(3), size_t(8), size_t(100), size_t(2000), size_t(50000), good.size() / 2, good.size() - 1}) {
        NeuralGraph g;
        std::string err;
        EXPECT_FALSE(g.load(good.data(), cut, err)) << "truncated at " << cut;
    }
    // random byte corruption in the header / tables region must never crash
    std::uniform_int_distribution<size_t> pos(0, 60000);
    for (int t = 0; t < 300; ++t) {
        auto bad = good;
        for (int k = 0; k < 4; ++k) bad[pos(rng)] ^= uint8_t(1u << (t % 8));
        NeuralGraph g;
        std::string err;
        (void)g.load(bad.data(), bad.size(), err);   // may or may not load, must not crash
    }
    // garbage
    std::vector<uint8_t> junk(100000);
    for (auto& v : junk) v = uint8_t(rng());
    NeuralGraph g;
    std::string err;
    EXPECT_FALSE(g.load(junk.data(), junk.size(), err));
}

TEST(ModelLoader, ChecksumDetectsCorruption) {
    const std::string tmp = ::testing::TempDir() + "nf_corrupt.nfm";
    auto bad = test::modelBytes();
    bad[bad.size() / 3] ^= 0x40;
    { std::ofstream f(tmp, std::ios::binary); f.write(reinterpret_cast<const char*>(bad.data()), std::streamsize(bad.size())); }
    std::vector<uint8_t> out;
    std::string err;
    EXPECT_FALSE(readVerifiedFile(tmp, NF_MODEL_SHA256, out, err));
    EXPECT_NE(err.find("corrupted"), std::string::npos);
    EXPECT_TRUE(readVerifiedFile(NF_MODEL_PATH, NF_MODEL_SHA256, out, err)) << err;
}
