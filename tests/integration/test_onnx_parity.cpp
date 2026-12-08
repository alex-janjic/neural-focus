// Native NeuralGraph executor vs ONNX Runtime (C++ API) on identical real speech spectra,
// with the recurrent state fed back independently in each runtime for 1000 frames.
#include "TestUtil.h"
#include "inference/NeuralGraph.h"

#include <Accelerate/Accelerate.h>
#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <sstream>

using namespace nf;

TEST(OnnxParity, NativeGraphMatchesOnnxRuntimeOnSpeech) {
    if (!std::filesystem::exists(NF_ONNX_PATH)) GTEST_SKIP() << "ONNX model not cached; run ./scripts/bootstrap.sh";
    NeuralGraph g;
    std::string err;
    const auto& bytes = test::modelBytes();
    ASSERT_TRUE(g.load(bytes.data(), bytes.size(), err)) << err;
    size_t ns = 0;
    float* spec = g.tensor("spec");
    float* st = g.tensor("state_in", &ns);
    const float* out = g.tensor("spec_e");
    const float* sto = g.tensor("state_out");
    std::vector<float> init(ns, 0.0f);
    size_t k = 0;
    for (const char* key : {"erb_norm_init", "spec_norm_init"}) {
        std::stringstream ss(g.metadata().at(key));
        std::string v;
        while (std::getline(ss, v, ',')) init[k++] = std::stof(v);
    }
    std::copy(init.begin(), init.end(), st);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "parity");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(1);
    Ort::Session sess(env, NF_ONNX_PATH, so);
    auto mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<float> ostate = init, ospec(962);
    int64_t shSpec[4] = {1, 1, 481, 2}, shState[1] = {int64_t(ns)};

    // real speech spectra (Vorbis-windowed 960-pt frames)
    const auto x = test::loadWav("tests/audio/ref_noisy_48k.wav").data[0];
    std::vector<float> win(960);
    for (int i = 0; i < 960; ++i) { const double s = std::sin(M_PI * (i + 0.5) / 960); win[size_t(i)] = float(std::sin(0.5 * M_PI * s * s)); }
    double maxErr = 0, maxRef = 0, maxStateErr = 0;
    const int frames = int((x.size() - 960) / 480);
    for (int f = 0; f < frames; ++f) {
        // naive DFT keeps the test independent of the production FFT code
        for (int b = 0; b < 481; ++b) {
            double re = 0, im = 0;
            for (int i = 0; i < 960; ++i) {
                const double v = double(x[size_t(f * 480 + i)]) * win[size_t(i)];
                re += v * std::cos(2 * M_PI * b * i / 960.0);
                im -= v * std::sin(2 * M_PI * b * i / 960.0);
            }
            ospec[size_t(2 * b)] = float(re);
            ospec[size_t(2 * b + 1)] = float(im);
        }
        std::copy(ospec.begin(), ospec.end(), spec);
        g.run();
        std::copy(sto, sto + ns, st);
        const char* inNames[] = {"spec", "state_in"};
        const char* outNames[] = {"spec_e", "state_out"};
        Ort::Value ins[2] = {Ort::Value::CreateTensor<float>(mi, ospec.data(), 962, shSpec, 4),
                             Ort::Value::CreateTensor<float>(mi, ostate.data(), ns, shState, 1)};
        auto outs = sess.Run(Ort::RunOptions{}, inNames, ins, 2, outNames, 2);
        const float* r = outs[0].GetTensorData<float>();
        const float* rs = outs[1].GetTensorData<float>();
        for (int i = 0; i < 962; ++i) {
            maxErr = std::max(maxErr, double(std::fabs(r[i] - out[i])));
            maxRef = std::max(maxRef, double(std::fabs(r[i])));
        }
        for (size_t i = 0; i < ns; ++i) maxStateErr = std::max(maxStateErr, double(std::fabs(rs[i] - sto[i])));
        std::copy(rs, rs + ns, ostate.begin());
    }
    std::printf("parity over %d frames: max |spec_e diff| %.3g (max |spec_e| %.3g, relative %.3g), max state diff %.3g\n",
                frames, maxErr, maxRef, maxErr / maxRef, maxStateErr);
    EXPECT_LT(maxErr / maxRef, 1e-4);
}
