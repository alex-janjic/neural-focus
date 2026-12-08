#pragma once
// Allocation-free executor for static-shape neural graphs in the Neural Focus `.nfm` format
// (produced offline by tools/convert_model.py from the pinned ONNX model).
//
// All tensors are allocated once in load(); run() performs no heap allocation, no locking,
// no system calls and no I/O, so it is safe to call from a real-time audio thread.
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nf {

enum class OpCode : uint16_t {
    View = 0, Add = 1, Sub = 2, Mul = 3, Div = 4,
    Sqrt = 10, Log = 11, Relu = 12, Sigmoid = 13, Tanh = 14, Square = 15,
    ReduceSum = 20, Slice = 21, Concat = 22, Transpose = 23, Pad = 24,
    Conv = 30, MatMul = 31, Gemm = 32, LayerNorm = 33, GRU = 34,
};

struct TensorInfo {
    std::string name;
    uint8_t kind = 0;               // 0 activation, 1 constant, 2 input, 3 output
    std::vector<int64_t> shape;
    size_t size = 0;                // element count
    float* data = nullptr;          // points into the arena or the weight blob
};

class NeuralGraph {
public:
    NeuralGraph();
    ~NeuralGraph();
    NeuralGraph(const NeuralGraph&) = delete;
    NeuralGraph& operator=(const NeuralGraph&) = delete;

    // Parses and validates a model image. Returns false with a reason on any malformed,
    // truncated or unsupported content. Not real-time safe.
    bool load(const void* bytes, size_t numBytes, std::string& error);
    bool loadFile(const std::string& path, std::string& error);

    bool isLoaded() const { return loaded_; }

    // Executes the whole graph once. Real-time safe.
    void run() noexcept;

    // Development aid (not real-time safe): runs the graph once, accumulating wall time per
    // op code into msPerOp (indexed by OpCode value, size >= 64).
    void runProfiled(std::vector<double>& msPerOp);

    // Tensor lookup (not real-time safe; resolve pointers once after load).
    float* tensor(const std::string& name, size_t* sizeOut = nullptr);
    const TensorInfo* info(const std::string& name) const;

    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    const std::vector<std::string>& inputNames() const { return inputs_; }
    const std::vector<std::string>& outputNames() const { return outputs_; }
    size_t activationBytes() const { return arenaFloats_ * sizeof(float); }
    size_t weightBytes() const { return weights_.size() * sizeof(float); }
    size_t nodeCount() const;

    struct Node;
private:
    bool prepare(std::string& error);
    void runRange(size_t begin, size_t end) noexcept;

    std::vector<TensorInfo> tensors_;
    std::vector<Node> nodes_;
    std::vector<float> weights_;
    std::vector<float> arena_;
    std::vector<float> scratch_;
    std::vector<std::vector<float>> packed_;
    size_t arenaFloats_ = 0;
    std::map<std::string, std::string> metadata_;
    std::vector<std::string> inputs_, outputs_;
    std::map<std::string, int> byName_;
    bool loaded_ = false;
};

} // namespace nf
