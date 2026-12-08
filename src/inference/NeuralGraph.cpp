#include "NeuralGraph.h"
#include "Gemm.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace nf {

namespace {
constexpr int kMaxRank = 6;
constexpr uint32_t kVersion = 1;

using Dims = std::array<int64_t, kMaxRank>;

// Left-pads a shape to kMaxRank with 1s.
Dims padShape(const std::vector<int64_t>& s) {
    Dims d;
    d.fill(1);
    const size_t off = kMaxRank - s.size();
    for (size_t i = 0; i < s.size(); ++i) d[off + i] = s[i];
    return d;
}

Dims contiguousStrides(const Dims& d) {
    Dims st;
    int64_t acc = 1;
    for (int i = kMaxRank - 1; i >= 0; --i) { st[i] = acc; acc *= d[i]; }
    return st;
}

int64_t product(const std::vector<int64_t>& s, size_t from = 0, size_t to = SIZE_MAX) {
    int64_t p = 1;
    for (size_t i = from; i < std::min(to, s.size()); ++i) p *= s[i];
    return p;
}

// --- tiny bounds-checked reader --------------------------------------------------------
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <typename T> T get() {
        T v{};
        if (!ok || size_t(end - p) < sizeof(T)) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str(size_t n) {
        if (!ok || size_t(end - p) < n) { ok = false; return {}; }
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
};

// --- minimal JSON reader for the flat metadata object ---------------------------------
// Accepts {"key": "string", "key": ["a", "b"], ...}. Values of other types are skipped.
struct Json {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    void ws() { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string string() {
        ws();
        std::string out;
        if (i >= s.size() || s[i] != '"') { ok = false; return out; }
        ++i;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': i += 4; out += '?'; break;
                    default: out += e;
                }
            } else out += c;
        }
        if (i >= s.size()) { ok = false; return out; }
        ++i;
        return out;
    }
    void skipValue() {
        ws();
        int depth = 0;
        while (i < s.size()) {
            char c = s[i];
            if (c == '"') { string(); if (depth == 0) return; continue; }
            if (c == '[' || c == '{') ++depth;
            if (c == ']' || c == '}') { if (depth == 0) return; --depth; ++i; if (depth == 0) return; continue; }
            if (c == ',' && depth == 0) return;
            ++i;
        }
    }
};

bool parseMeta(const std::string& js, std::map<std::string, std::string>& meta,
               std::vector<std::string>& inputs, std::vector<std::string>& outputs) {
    Json j{js};
    if (!j.lit('{')) return false;
    if (j.lit('}')) return true;
    do {
        std::string key = j.string();
        if (!j.ok || !j.lit(':')) return false;
        j.ws();
        if (j.i < js.size() && js[j.i] == '"') {
            meta[key] = j.string();
        } else if (j.i < js.size() && js[j.i] == '[' && (key == "inputs" || key == "outputs")) {
            ++j.i;
            auto& list = key == "inputs" ? inputs : outputs;
            if (!j.lit(']')) {
                do { list.push_back(j.string()); } while (j.ok && j.lit(','));
                if (!j.lit(']')) return false;
            }
        } else {
            j.skipValue();
        }
        if (!j.ok) return false;
    } while (j.lit(','));
    return j.lit('}');
}

// out = sigmoid(in), vectorised (vForce, allocation-free); in and out may alias.
inline void sigmoidv(float* out, const float* in, int n) noexcept {
    for (int i = 0; i < n; ++i) out[i] = -in[i];
    vvexpf(out, out, &n);
    for (int i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + out[i]);
}

} // namespace

// ---------------------------------------------------------------------------------------
struct NeuralGraph::Node {
    OpCode op;
    std::vector<int> in, out;
    std::vector<int64_t> ints;
    std::vector<float> floats;
    // execution plan (filled in prepare)
    Dims shape{}, sa{}, sb{}, start{};
    int64_t p[16] = {};
    const float* packed = nullptr;   // pre-transposed constant weights
};

NeuralGraph::NeuralGraph() = default;
NeuralGraph::~NeuralGraph() = default;
size_t NeuralGraph::nodeCount() const { return nodes_.size(); }

bool NeuralGraph::loadFile(const std::string& path, std::string& error) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { error = "cannot open model file: " + path; return false; }
    const auto n = static_cast<size_t>(f.tellg());
    if (n == 0 || n > (512u << 20)) { error = "model file has invalid size"; return false; }
    std::vector<char> buf(n);
    f.seekg(0);
    if (!f.read(buf.data(), static_cast<std::streamsize>(n))) { error = "cannot read model file"; return false; }
    return load(buf.data(), n, error);
}

bool NeuralGraph::load(const void* bytes, size_t numBytes, std::string& error) {
    loaded_ = false;
    tensors_.clear(); nodes_.clear(); weights_.clear(); arena_.clear(); scratch_.clear(); packed_.clear();
    metadata_.clear(); inputs_.clear(); outputs_.clear(); byName_.clear();

    const auto* base = static_cast<const uint8_t*>(bytes);
    Reader r{base, base + numBytes};
    if (r.str(4) != "NFM1") { error = "not a Neural Focus model (bad magic)"; return false; }
    if (r.get<uint32_t>() != kVersion) { error = "unsupported model format version"; return false; }
    const auto metaLen = r.get<uint32_t>();
    if (metaLen > (1u << 24)) { error = "corrupt model header"; return false; }
    const std::string metaJson = r.str(metaLen);
    if (!r.ok || !parseMeta(metaJson, metadata_, inputs_, outputs_)) { error = "corrupt model metadata"; return false; }

    const auto nt = r.get<uint32_t>();
    if (!r.ok || nt == 0 || nt > 1000000) { error = "corrupt tensor table"; return false; }
    tensors_.resize(nt);
    std::vector<uint64_t> constOffsets(nt, 0);
    for (uint32_t i = 0; i < nt; ++i) {
        auto& t = tensors_[i];
        const auto nl = r.get<uint32_t>();
        if (nl > 4096) { error = "corrupt tensor name"; return false; }
        t.name = r.str(nl);
        t.kind = r.get<uint8_t>();
        const auto rank = r.get<uint8_t>();
        if (rank > kMaxRank || t.kind > 3) { error = "unsupported tensor rank/kind for " + t.name; return false; }
        t.shape.resize(rank);
        for (auto& d : t.shape) {
            d = r.get<int64_t>();
            if (d < 0 || d > (1 << 24)) { error = "invalid dimension in " + t.name; return false; }
        }
        constOffsets[i] = r.get<uint64_t>();
        uint64_t count = 1;
        for (auto d : t.shape) {
            count *= uint64_t(d);
            if (count > (uint64_t(1) << 28)) { error = "tensor too large: " + t.name; return false; }
        }
        t.size = static_cast<size_t>(count);
        if (!r.ok) { error = "truncated tensor table"; return false; }
        byName_[t.name] = static_cast<int>(i);
    }

    const auto nn = r.get<uint32_t>();
    if (!r.ok || nn > 1000000) { error = "corrupt node table"; return false; }
    nodes_.resize(nn);
    for (auto& n : nodes_) {
        n.op = static_cast<OpCode>(r.get<uint16_t>());
        const auto ni = r.get<uint8_t>();
        const auto no = r.get<uint8_t>();
        n.in.resize(ni); n.out.resize(no);
        for (auto& v : n.in) v = r.get<int32_t>();
        for (auto& v : n.out) v = r.get<int32_t>();
        const auto nint = r.get<uint32_t>();
        if (nint > 256) { error = "corrupt node params"; return false; }
        n.ints.resize(nint);
        for (auto& v : n.ints) v = r.get<int64_t>();
        const auto nfl = r.get<uint32_t>();
        if (nfl > 256) { error = "corrupt node params"; return false; }
        n.floats.resize(nfl);
        for (auto& v : n.floats) v = r.get<float>();
        if (!r.ok) { error = "truncated node table"; return false; }
        for (int v : n.in) if (v < -1 || v >= int(nt)) { error = "node references unknown tensor"; return false; }
        for (int v : n.out) if (v < 0 || v >= int(nt)) { error = "node references unknown tensor"; return false; }
    }

    // weight blob (64-byte aligned position relative to file start)
    size_t pos = size_t(r.p - base);
    pos = (pos + 63) & ~size_t(63);
    if (pos + 8 > numBytes) { error = "truncated model (no weights)"; return false; }
    r.p = base + pos;
    const auto blobLen = r.get<uint64_t>();
    pos = size_t(r.p - base);
    pos = (pos + 63) & ~size_t(63);
    if (blobLen % 4 != 0 || pos > numBytes || blobLen > numBytes - pos) { error = "truncated model weights"; return false; }
    weights_.resize(blobLen / 4);
    if (blobLen) std::memcpy(weights_.data(), base + pos, blobLen);

    // assign constant pointers
    for (uint32_t i = 0; i < nt; ++i) {
        auto& t = tensors_[i];
        if (t.kind != 1) continue;
        if (constOffsets[i] % 4 != 0 || constOffsets[i] / 4 + t.size > weights_.size()) {
            error = "constant out of range: " + t.name;
            return false;
        }
        t.data = weights_.data() + constOffsets[i] / 4;
    }
    for (auto& nm : inputs_) if (!byName_.count(nm)) { error = "missing input tensor " + nm; return false; }
    for (auto& nm : outputs_) if (!byName_.count(nm)) { error = "missing output tensor " + nm; return false; }

    if (!prepare(error)) return false;

    // sanity check: weights must be finite
    for (float w : weights_) if (!std::isfinite(w)) { error = "model contains non-finite weights"; return false; }

    loaded_ = true;
    run();   // warm up / touch all pages once (not on the audio thread)
    for (auto& t : tensors_) if (t.kind != 1 && t.data) std::fill(t.data, t.data + t.size, 0.0f);
    return true;
}

bool NeuralGraph::prepare(std::string& error) {
    // 1) memory plan: every non-view activation/input/output gets its own region.
    std::vector<bool> isViewOut(tensors_.size(), false);
    for (auto& n : nodes_) if (n.op == OpCode::View) {
        if (n.in.size() != 1 || n.out.size() != 1) { error = "bad View node"; return false; }
        isViewOut[size_t(n.out[0])] = true;
    }
    size_t total = 0;
    std::vector<size_t> offset(tensors_.size(), SIZE_MAX);
    for (size_t i = 0; i < tensors_.size(); ++i) {
        if (tensors_[i].kind == 1 || isViewOut[i]) continue;
        offset[i] = total;
        total += (tensors_[i].size + 15) & ~size_t(15);
    }
    arena_.assign(total + 16, 0.0f);
    arenaFloats_ = total;
    for (size_t i = 0; i < tensors_.size(); ++i)
        if (offset[i] != SIZE_MAX) tensors_[i].data = arena_.data() + offset[i];

    std::vector<bool> produced(tensors_.size(), false);
    for (size_t i = 0; i < tensors_.size(); ++i) if (tensors_[i].kind == 1 || tensors_[i].kind == 2) produced[i] = true;

    size_t scratch = 0;
    auto T = [&](int id) -> TensorInfo& { return tensors_[size_t(id)]; };

    for (auto& n : nodes_) {
        for (int id : n.in) if (id >= 0 && !produced[size_t(id)]) { error = "graph not topologically ordered at " + T(id).name; return false; }
        for (int id : n.out) {
            if (produced[size_t(id)]) { error = "tensor written twice: " + T(id).name; return false; }
            produced[size_t(id)] = true;
        }
        auto need = [&](bool cond, const char* what) { if (!cond) error = std::string("invalid ") + what + " node"; return cond; };
        {
            // arity: (min inputs, max inputs, outputs); -1 tensor ids are never valid here
            size_t lo = 1, hi = 1, outs = 1;
            switch (n.op) {
                case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Div: case OpCode::MatMul: lo = hi = 2; break;
                case OpCode::Concat: lo = 1; hi = 64; break;
                case OpCode::Conv: case OpCode::Gemm: case OpCode::LayerNorm: lo = 2; hi = 3; break;
                case OpCode::GRU: lo = hi = 5; outs = 2; break;
                default: break;
            }
            if (!need(n.in.size() >= lo && n.in.size() <= hi && n.out.size() == outs, "arity of")) return false;
            for (int id : n.in) if (!need(id >= 0, "optional-input in")) return false;
        }
        switch (n.op) {
            case OpCode::View: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                if (!need(a.size == o.size, "View")) return false;
                o.data = a.data;
                break;
            }
            case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Div: {
                if (!need(n.in.size() == 2 && n.out.size() == 1, "binary")) return false;
                auto& a = T(n.in[0]); auto& b = T(n.in[1]); auto& o = T(n.out[0]);
                Dims da = padShape(a.shape), db = padShape(b.shape), dout = padShape(o.shape);
                Dims sa = contiguousStrides(da), sb = contiguousStrides(db);
                for (int d = 0; d < kMaxRank; ++d) {
                    if (da[d] != dout[d]) { if (!need(da[d] == 1, "broadcast")) return false; sa[d] = 0; }
                    if (db[d] != dout[d]) { if (!need(db[d] == 1, "broadcast")) return false; sb[d] = 0; }
                }
                n.shape = dout; n.sa = sa; n.sb = sb;
                n.p[0] = (a.size == o.size && b.size == o.size) ? 1 : (b.size == 1 ? 2 : (a.size == 1 ? 3 : 0));
                break;
            }
            case OpCode::Sqrt: case OpCode::Log: case OpCode::Relu: case OpCode::Sigmoid:
            case OpCode::Tanh: case OpCode::Square:
                if (!need(n.in.size() == 1 && n.out.size() == 1 && T(n.in[0]).size == T(n.out[0]).size, "unary")) return false;
                break;
            case OpCode::ReduceSum: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                if (!need(a.shape.size() == o.shape.size(), "ReduceSum")) return false;
                for (size_t d = 0; d < a.shape.size(); ++d)
                    if (!need(o.shape[d] == 1 || o.shape[d] == a.shape[d], "ReduceSum")) return false;
                Dims da = padShape(a.shape), dout = padShape(o.shape);
                Dims so = contiguousStrides(dout);
                for (int d = 0; d < kMaxRank; ++d) if (dout[d] == 1 && da[d] != 1) so[d] = 0;
                n.shape = da; n.sa = so;
                break;
            }
            case OpCode::Slice: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                const size_t rank = a.shape.size();
                if (!need(n.ints.size() == rank * 3 && o.shape.size() == rank, "Slice")) return false;
                Dims da = padShape(a.shape), sa = contiguousStrides(da);
                Dims start; start.fill(0);
                Dims step; step.fill(1);
                const size_t off = kMaxRank - rank;
                for (size_t d = 0; d < rank; ++d) {
                    start[off + d] = n.ints[d * 3];
                    step[off + d] = n.ints[d * 3 + 2];
                    const int64_t len = (n.ints[d * 3 + 1] - n.ints[d * 3] + step[off + d] - 1) / step[off + d];
                    if (!need(len == o.shape[d] && start[off + d] >= 0 && n.ints[d * 3 + 1] <= a.shape[d], "Slice")) return false;
                }
                int64_t base = 0;
                for (int d = 0; d < kMaxRank; ++d) { base += start[d] * sa[d]; sa[d] *= step[d]; }
                n.shape = padShape(o.shape); n.sa = sa; n.p[0] = base;
                break;
            }
            case OpCode::Concat: {
                auto& o = T(n.out[0]);
                if (!need(n.ints.size() == 1 && n.ints[0] >= 0 && size_t(n.ints[0]) < o.shape.size(), "Concat")) return false;
                const auto axis = size_t(n.ints[0]);
                int64_t sum = 0;
                for (int id : n.in) {
                    auto& a = T(id);
                    if (!need(a.shape.size() == o.shape.size(), "Concat")) return false;
                    for (size_t d = 0; d < a.shape.size(); ++d)
                        if (d != axis && !need(a.shape[d] == o.shape[d], "Concat")) return false;
                    sum += a.shape[axis];
                }
                if (!need(sum == o.shape[axis], "Concat")) return false;
                n.p[0] = product(o.shape, 0, axis);   // outer
                break;
            }
            case OpCode::Transpose: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                const size_t rank = a.shape.size();
                if (!need(n.ints.size() == rank && o.shape.size() == rank, "Transpose")) return false;
                {
                    std::vector<bool> seen(rank, false);
                    for (auto v : n.ints) {
                        if (!need(v >= 0 && size_t(v) < rank && !seen[size_t(v)], "Transpose perm")) return false;
                        seen[size_t(v)] = true;
                    }
                }
                Dims da = padShape(a.shape), sa0 = contiguousStrides(da);
                Dims sa; sa.fill(0);
                const size_t off = kMaxRank - rank;
                for (size_t d = 0; d < rank; ++d) {
                    if (!need(o.shape[d] == a.shape[size_t(n.ints[d])], "Transpose")) return false;
                    sa[off + d] = sa0[off + size_t(n.ints[d])];
                }
                n.shape = padShape(o.shape); n.sa = sa;
                break;
            }
            case OpCode::Pad: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                const size_t rank = a.shape.size();
                if (!need(n.ints.size() == 1 + 2 * rank && o.shape.size() == rank, "Pad")) return false;
                for (size_t d = 0; d < rank; ++d) {
                    const auto b = n.ints[1 + d], e = n.ints[1 + rank + d];
                    if (!need(b >= 0 && e >= 0 && o.shape[d] == a.shape[d] + b + e, "Pad")) return false;
                    if (n.ints[0] == 1 && !need(b < a.shape[d] && e < a.shape[d], "reflect Pad")) return false;
                }
                break;
            }
            case OpCode::Conv: {
                auto& x = T(n.in[0]); auto& w = T(n.in[1]); auto& o = T(n.out[0]);
                if (!need(x.shape.size() == 4 && w.shape.size() == 4 && o.shape.size() == 4 && x.shape[0] == 1 && n.ints.size() == 11, "Conv")) return false;
                const int64_t g = n.ints[0], kh = n.ints[1], kw = n.ints[2];
                const int64_t C = x.shape[1], M = w.shape[0];
                if (!need(g > 0 && C % g == 0 && M % g == 0 && w.shape[1] == C / g && w.shape[2] == kh && w.shape[3] == kw && o.shape[1] == M, "Conv")) return false;
                const int64_t sh = n.ints[3], sw = n.ints[4], dh = n.ints[5], dw = n.ints[6];
                const int64_t pt = n.ints[7], pl = n.ints[8], pb = n.ints[9], pr = n.ints[10];
                const int64_t OH = (x.shape[2] + pt + pb - dh * (kh - 1) - 1) / sh + 1;
                const int64_t OW = (x.shape[3] + pl + pr - dw * (kw - 1) - 1) / sw + 1;
                if (!need(OH == o.shape[2] && OW == o.shape[3], "Conv shape")) return false;
                if (n.in.size() > 2 && !need(T(n.in[2]).size == size_t(M), "Conv bias")) return false;
                const bool depthwise = (C / g == 1 && M / g == 1);
                const bool pointwise = (kh == 1 && kw == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && pb == 0 && pr == 0 && g == 1);
                n.p[0] = depthwise ? 1 : (pointwise ? 2 : 0);
                if (n.p[0] == 0) scratch = std::max<size_t>(scratch, size_t((C / g) * kh * kw * OH * OW));
                break;
            }
            case OpCode::MatMul: {
                auto& a = T(n.in[0]); auto& b = T(n.in[1]); auto& o = T(n.out[0]);
                if (!need(a.shape.size() >= 2 && b.shape.size() >= 2 && o.shape.size() >= 2, "MatMul (rank>=2)")) return false;
                const int64_t M = a.shape[a.shape.size() - 2], K = a.shape.back();
                const int64_t K2 = b.shape[b.shape.size() - 2], N = b.shape.back();
                if (!need(K == K2 && o.shape.back() == N && o.shape[o.shape.size() - 2] == M, "MatMul")) return false;
                // batch dims
                std::vector<int64_t> ab(a.shape.begin(), a.shape.end() - 2), bb(b.shape.begin(), b.shape.end() - 2), ob(o.shape.begin(), o.shape.end() - 2);
                if (!need(ob.size() <= 4, "MatMul batch rank")) return false;
                Dims da = padShape(ab), db = padShape(bb), dout = padShape(ob);
                Dims sa = contiguousStrides(da), sb = contiguousStrides(db);
                for (int d = 0; d < kMaxRank; ++d) {
                    if (da[d] != dout[d]) { if (!need(da[d] == 1, "MatMul broadcast")) return false; sa[d] = 0; }
                    if (db[d] != dout[d]) { if (!need(db[d] == 1, "MatMul broadcast")) return false; sb[d] = 0; }
                }
                n.shape = dout; n.sa = sa; n.sb = sb;
                n.p[0] = M; n.p[1] = K; n.p[2] = N;
                n.p[3] = product(bb) == 1 && product(ab) == product(ob) ? 1 : 0;   // fold batch into M
                n.p[4] = product(ob);
                break;
            }
            case OpCode::Gemm: {
                auto& a = T(n.in[0]); auto& b = T(n.in[1]); auto& o = T(n.out[0]);
                if (!need(a.shape.size() == 2 && b.shape.size() == 2 && o.shape.size() == 2 && n.ints.size() == 2 && n.floats.size() == 2, "Gemm")) return false;
                const bool ta = n.ints[0], tb = n.ints[1];
                const int64_t M = ta ? a.shape[1] : a.shape[0], K = ta ? a.shape[0] : a.shape[1];
                const int64_t N = tb ? b.shape[0] : b.shape[1], K2 = tb ? b.shape[1] : b.shape[0];
                if (!need(K == K2 && o.shape[0] == M && o.shape[1] == N && !ta, "Gemm")) return false;
                n.p[0] = M; n.p[1] = K; n.p[2] = N;
                scratch = std::max<size_t>(scratch, size_t(M * N));
                if (tb) {
                    if (!need(b.kind == 1, "Gemm (transB needs constant B)")) return false;
                    packed_.emplace_back(size_t(K * N));
                    auto& pk = packed_.back();
                    for (int64_t k = 0; k < K; ++k) for (int64_t j = 0; j < N; ++j) pk[size_t(k * N + j)] = b.data[j * K + k];
                    n.packed = pk.data();
                }
                if (n.in.size() > 2) {
                    auto& c = T(n.in[2]);
                    Dims dc = padShape(c.shape), dout = padShape(o.shape), sc = contiguousStrides(dc);
                    for (int d = 0; d < kMaxRank; ++d) if (dc[d] != dout[d]) { if (!need(dc[d] == 1, "Gemm bias")) return false; sc[d] = 0; }
                    n.sb = sc;
                }
                break;
            }
            case OpCode::LayerNorm: {
                auto& x = T(n.in[0]);
                if (!need(n.ints.size() == 1 && n.floats.size() == 1 && n.in.size() >= 2, "LayerNorm")) return false;
                if (!need(n.ints[0] >= 0 && size_t(n.ints[0]) < x.shape.size() && T(n.out[0]).size == x.size, "LayerNorm")) return false;
                const auto axis = size_t(n.ints[0]);
                const int64_t inner = product(x.shape, axis);
                if (!need(int64_t(T(n.in[1]).size) == inner && (n.in.size() < 3 || int64_t(T(n.in[2]).size) == inner), "LayerNorm")) return false;
                n.p[0] = product(x.shape, 0, axis); n.p[1] = inner;
                break;
            }
            case OpCode::GRU: {
                auto& x = T(n.in[0]); auto& w = T(n.in[1]); auto& rr = T(n.in[2]);
                if (!need(n.ints.size() == 3 && n.ints[2] == 0 && n.in.size() == 5 && n.out.size() == 2, "GRU")) return false;
                const int64_t H = n.ints[0], D = n.ints[1] == 2 ? 2 : 1;
                if (!need(x.shape.size() == 3 && x.shape[1] == 1, "GRU (batch 1)")) return false;
                const int64_t Tn = x.shape[0], I = x.shape[2];
                if (!need(w.shape == std::vector<int64_t>{D, 3 * H, I} && rr.shape == std::vector<int64_t>{D, 3 * H, H}
                          && int64_t(T(n.in[3]).size) == D * 6 * H && int64_t(T(n.in[4]).size) == D * H
                          && int64_t(T(n.out[0]).size) == Tn * D * H && int64_t(T(n.out[1]).size) == D * H, "GRU")) return false;
                n.p[0] = Tn; n.p[1] = I; n.p[2] = H; n.p[3] = D;
                if (!need(w.kind == 1, "GRU (constant W)")) return false;
                packed_.emplace_back(size_t(D * I * 3 * H));
                auto& pk = packed_.back();
                for (int64_t d = 0; d < D; ++d)
                    for (int64_t i = 0; i < I; ++i)
                        for (int64_t j = 0; j < 3 * H; ++j) pk[size_t(d * I * 3 * H + i * 3 * H + j)] = w.data[d * 3 * H * I + j * I + i];
                n.packed = pk.data();
                scratch = std::max<size_t>(scratch, size_t(Tn * 3 * H + 3 * H + H + 3 * H + 16));
                break;
            }
            default:
                error = "unknown op code " + std::to_string(int(n.op));
                return false;
        }
    }
    for (auto& nm : outputs_) if (!produced[size_t(byName_[nm])]) { error = "output never produced: " + nm; return false; }
    for (auto& t : tensors_) if (!t.data && t.size) { error = "tensor without storage: " + t.name; return false; }
    scratch_.assign(scratch + 16, 0.0f);
    return true;
}

float* NeuralGraph::tensor(const std::string& name, size_t* sizeOut) {
    auto it = byName_.find(name);
    if (it == byName_.end()) return nullptr;
    auto& t = tensors_[size_t(it->second)];
    if (sizeOut) *sizeOut = t.size;
    return t.data;
}

const TensorInfo* NeuralGraph::info(const std::string& name) const {
    auto it = byName_.find(name);
    return it == byName_.end() ? nullptr : &tensors_[size_t(it->second)];
}

// ----------------------------------------------------------------------------- kernels
namespace {

template <typename F>
void forEach6(const Dims& shape, F&& f) {
    // iterate all indices of the leading 5 dims; f(i0..i4) handles the innermost dim
    for (int64_t a = 0; a < shape[0]; ++a)
    for (int64_t b = 0; b < shape[1]; ++b)
    for (int64_t c = 0; c < shape[2]; ++c)
    for (int64_t d = 0; d < shape[3]; ++d)
    for (int64_t e = 0; e < shape[4]; ++e)
        f(a, b, c, d, e);
}

template <typename Op>
void binaryOp(const NeuralGraph::Node& n, const float* A, const float* B, float* O, size_t size, Op op) {
    if (n.p[0] == 1) { for (size_t i = 0; i < size; ++i) O[i] = op(A[i], B[i]); return; }
    if (n.p[0] == 2) { const float b = B[0]; for (size_t i = 0; i < size; ++i) O[i] = op(A[i], b); return; }
    if (n.p[0] == 3) { const float a = A[0]; for (size_t i = 0; i < size; ++i) O[i] = op(a, B[i]); return; }
    const auto& s = n.shape; const auto& sa = n.sa; const auto& sb = n.sb;
    const int64_t L = s[5], la = sa[5], lb = sb[5];
    float* o = O;
    forEach6(s, [&](int64_t i0, int64_t i1, int64_t i2, int64_t i3, int64_t i4) {
        const float* a = A + i0 * sa[0] + i1 * sa[1] + i2 * sa[2] + i3 * sa[3] + i4 * sa[4];
        const float* b = B + i0 * sb[0] + i1 * sb[1] + i2 * sb[2] + i3 * sb[3] + i4 * sb[4];
        for (int64_t k = 0; k < L; ++k) o[k] = op(a[k * la], b[k * lb]);
        o += L;
    });
}

void stridedCopy(const Dims& shape, const Dims& sa, const float* A, float* O) {
    const int64_t L = shape[5], la = sa[5];
    float* o = O;
    forEach6(shape, [&](int64_t i0, int64_t i1, int64_t i2, int64_t i3, int64_t i4) {
        const float* a = A + i0 * sa[0] + i1 * sa[1] + i2 * sa[2] + i3 * sa[3] + i4 * sa[4];
        if (la == 1) std::memcpy(o, a, size_t(L) * sizeof(float));
        else for (int64_t k = 0; k < L; ++k) o[k] = a[k * la];
        o += L;
    });
}

} // namespace

void NeuralGraph::run() noexcept { runRange(0, nodes_.size()); }

void NeuralGraph::runProfiled(std::vector<double>& msPerOp) {
    if (msPerOp.size() < 64) msPerOp.resize(64, 0.0);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        runRange(i, i + 1);
        msPerOp[size_t(nodes_[i].op)] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void NeuralGraph::runRange(size_t begin, size_t end) noexcept {
    auto T = [&](int id) -> TensorInfo& { return tensors_[size_t(id)]; };
    float* scratch = scratch_.data();

    for (size_t ni = begin; ni < end; ++ni) {
        const auto& n = nodes_[ni];
        switch (n.op) {
            case OpCode::View: break;
            case OpCode::Add: binaryOp(n, T(n.in[0]).data, T(n.in[1]).data, T(n.out[0]).data, T(n.out[0]).size, [](float a, float b) { return a + b; }); break;
            case OpCode::Sub: binaryOp(n, T(n.in[0]).data, T(n.in[1]).data, T(n.out[0]).data, T(n.out[0]).size, [](float a, float b) { return a - b; }); break;
            case OpCode::Mul: binaryOp(n, T(n.in[0]).data, T(n.in[1]).data, T(n.out[0]).data, T(n.out[0]).size, [](float a, float b) { return a * b; }); break;
            case OpCode::Div: binaryOp(n, T(n.in[0]).data, T(n.in[1]).data, T(n.out[0]).data, T(n.out[0]).size, [](float a, float b) { return a / b; }); break;
            case OpCode::Sqrt: { auto& a = T(n.in[0]); float* o = T(n.out[0]).data; for (size_t i = 0; i < a.size; ++i) o[i] = std::sqrt(a.data[i]); break; }
            case OpCode::Log: { auto& a = T(n.in[0]); float* o = T(n.out[0]).data; for (size_t i = 0; i < a.size; ++i) o[i] = std::log(a.data[i]); break; }
            case OpCode::Relu: { auto& a = T(n.in[0]); float* o = T(n.out[0]).data; for (size_t i = 0; i < a.size; ++i) o[i] = std::max(a.data[i], 0.0f); break; }
            case OpCode::Square: { auto& a = T(n.in[0]); float* o = T(n.out[0]).data; for (size_t i = 0; i < a.size; ++i) o[i] = a.data[i] * a.data[i]; break; }
            case OpCode::Sigmoid: {
                auto& a = T(n.in[0]); float* o = T(n.out[0]).data;
                sigmoidv(o, a.data, int(a.size));
                break;
            }
            case OpCode::Tanh: {
                auto& a = T(n.in[0]); float* o = T(n.out[0]).data;
                const int cnt = int(a.size);
                vvtanhf(o, a.data, &cnt);
                break;
            }
            case OpCode::ReduceSum: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                std::fill(o.data, o.data + o.size, 0.0f);
                const auto& s = n.shape; const auto& so = n.sa;
                const float* src = a.data;
                forEach6(s, [&](int64_t i0, int64_t i1, int64_t i2, int64_t i3, int64_t i4) {
                    float* dst = o.data + i0 * so[0] + i1 * so[1] + i2 * so[2] + i3 * so[3] + i4 * so[4];
                    for (int64_t k = 0; k < s[5]; ++k) dst[k * so[5]] += src[k];
                    src += s[5];
                });
                break;
            }
            case OpCode::Slice: stridedCopy(n.shape, n.sa, T(n.in[0]).data + n.p[0], T(n.out[0]).data); break;
            case OpCode::Transpose: stridedCopy(n.shape, n.sa, T(n.in[0]).data, T(n.out[0]).data); break;
            case OpCode::Concat: {
                auto& o = T(n.out[0]);
                const auto axis = size_t(n.ints[0]);
                const int64_t outer = n.p[0];
                float* dst = o.data;
                for (int64_t i = 0; i < outer; ++i) {
                    for (int id : n.in) {
                        auto& a = T(id);
                        const int64_t chunk = product(a.shape, axis);
                        std::memcpy(dst, a.data + i * chunk, size_t(chunk) * sizeof(float));
                        dst += chunk;
                    }
                }
                break;
            }
            case OpCode::Pad: {
                auto& a = T(n.in[0]); auto& o = T(n.out[0]);
                const size_t rank = a.shape.size();
                const bool reflect = n.ints[0] == 1;
                const float cval = n.floats.empty() ? 0.0f : n.floats[0];
                Dims ia = padShape(a.shape), sa = contiguousStrides(ia), io = padShape(o.shape);
                Dims pb; pb.fill(0);
                for (size_t d = 0; d < rank; ++d) pb[kMaxRank - rank + d] = n.ints[1 + d];
                size_t k = 0;
                int64_t idx[kMaxRank];
                for (idx[0] = 0; idx[0] < io[0]; ++idx[0])
                for (idx[1] = 0; idx[1] < io[1]; ++idx[1])
                for (idx[2] = 0; idx[2] < io[2]; ++idx[2])
                for (idx[3] = 0; idx[3] < io[3]; ++idx[3])
                for (idx[4] = 0; idx[4] < io[4]; ++idx[4])
                for (idx[5] = 0; idx[5] < io[5]; ++idx[5]) {
                    int64_t off = 0; bool inside = true;
                    for (int d = 0; d < kMaxRank; ++d) {
                        int64_t i = idx[d] - pb[d];
                        if (i < 0 || i >= ia[d]) {
                            if (!reflect) { inside = false; break; }
                            i = i < 0 ? -i : 2 * (ia[d] - 1) - i;
                        }
                        off += i * sa[d];
                    }
                    o.data[k++] = inside ? a.data[off] : cval;
                }
                break;
            }
            case OpCode::Conv: {
                auto& x = T(n.in[0]); auto& w = T(n.in[1]); auto& o = T(n.out[0]);
                const float* bias = n.in.size() > 2 ? T(n.in[2]).data : nullptr;
                const int64_t g = n.ints[0], kh = n.ints[1], kw = n.ints[2], sh = n.ints[3], sw = n.ints[4];
                const int64_t dh = n.ints[5], dw = n.ints[6], pt = n.ints[7], pl = n.ints[8];
                const int64_t C = x.shape[1], H = x.shape[2], W = x.shape[3];
                const int64_t M = o.shape[1], OH = o.shape[2], OW = o.shape[3];
                const int64_t Cg = C / g, Mg = M / g, OHW = OH * OW;
                if (n.p[0] == 1 && kh == 1 && H == 1 && OH == 1 && pt == 0) {   // depthwise 1-D (1 x kw)
                    for (int64_t m = 0; m < M; ++m) {
                        const float* xin = x.data + m * W;
                        const float* wk = w.data + m * kw;
                        float* out = o.data + m * OW;
                        const float b = bias ? bias[m] : 0.0f;
                        for (int64_t ow = 0; ow < OW; ++ow) {
                            const int64_t iw0 = ow * sw - pl;
                            float acc = b;
                            if (iw0 >= 0 && iw0 + (kw - 1) * dw < W) {
                                for (int64_t j = 0; j < kw; ++j) acc += xin[iw0 + j * dw] * wk[j];
                            } else {
                                for (int64_t j = 0; j < kw; ++j) {
                                    const int64_t iw = iw0 + j * dw;
                                    if (iw >= 0 && iw < W) acc += xin[iw] * wk[j];
                                }
                            }
                            out[ow] = acc;
                        }
                    }
                    break;
                }
                if (n.p[0] == 1) {   // depthwise: one input channel per output channel
                    for (int64_t m = 0; m < M; ++m) {
                        const float* xin = x.data + m * H * W;
                        const float* wk = w.data + m * kh * kw;
                        float* out = o.data + m * OHW;
                        const float b = bias ? bias[m] : 0.0f;
                        for (int64_t oh = 0; oh < OH; ++oh)
                            for (int64_t ow = 0; ow < OW; ++ow) {
                                float acc = b;
                                for (int64_t i = 0; i < kh; ++i) {
                                    const int64_t ih = oh * sh - pt + i * dh;
                                    if (ih < 0 || ih >= H) continue;
                                    for (int64_t j = 0; j < kw; ++j) {
                                        const int64_t iw = ow * sw - pl + j * dw;
                                        if (iw < 0 || iw >= W) continue;
                                        acc += xin[ih * W + iw] * wk[i * kw + j];
                                    }
                                }
                                out[oh * OW + ow] = acc;
                            }
                    }
                    break;
                }
                if (n.p[0] == 2) {   // pointwise 1x1: out[M, HW] = W[M, C] * x[C, HW]
                    gemm(int(M), int(OHW), int(C), w.data, int(C), x.data, int(OHW), o.data, int(OHW), false);
                } else {
                    for (int64_t gi = 0; gi < g; ++gi) {
                        // im2col: rows (c, i, j), cols (oh, ow)
                        float* col = scratch;
                        for (int64_t c = 0; c < Cg; ++c)
                            for (int64_t i = 0; i < kh; ++i)
                                for (int64_t j = 0; j < kw; ++j) {
                                    const float* xin = x.data + (gi * Cg + c) * H * W;
                                    for (int64_t oh = 0; oh < OH; ++oh) {
                                        const int64_t ih = oh * sh - pt + i * dh;
                                        for (int64_t ow = 0; ow < OW; ++ow) {
                                            const int64_t iw = ow * sw - pl + j * dw;
                                            *col++ = (ih < 0 || ih >= H || iw < 0 || iw >= W) ? 0.0f : xin[ih * W + iw];
                                        }
                                    }
                                }
                        const int64_t R = Cg * kh * kw;
                        gemm(int(Mg), int(OHW), int(R), w.data + gi * Mg * R, int(R), scratch, int(OHW),
                             o.data + gi * Mg * OHW, int(OHW), false);
                    }
                }
                if (bias)
                    for (int64_t m = 0; m < M; ++m) { float* out = o.data + m * OHW; const float b = bias[m]; for (int64_t k = 0; k < OHW; ++k) out[k] += b; }
                break;
            }
            case OpCode::MatMul: {
                auto& a = T(n.in[0]); auto& b = T(n.in[1]); auto& o = T(n.out[0]);
                const int64_t M = n.p[0], K = n.p[1], N = n.p[2];
                if (n.p[3]) {
                    const int64_t MM = M * n.p[4];
                    gemm(int(MM), int(N), int(K), a.data, int(K), b.data, int(N), o.data, int(N), false);
                    break;
                }
                const auto& s = n.shape; const auto& sa = n.sa; const auto& sb = n.sb;
                float* out = o.data;
                for (int64_t i2 = 0; i2 < s[2]; ++i2)
                for (int64_t i3 = 0; i3 < s[3]; ++i3)
                for (int64_t i4 = 0; i4 < s[4]; ++i4)
                for (int64_t i5 = 0; i5 < s[5]; ++i5) {
                    const int64_t ia = i2 * sa[2] + i3 * sa[3] + i4 * sa[4] + i5 * sa[5];
                    const int64_t ib = i2 * sb[2] + i3 * sb[3] + i4 * sb[4] + i5 * sb[5];
                    const float* pa = a.data + ia * M * K;
                    const float* pb = b.data + ib * K * N;
                    gemm(int(M), int(N), int(K), pa, int(K), pb, int(N), out, int(N), false);
                    out += M * N;
                }
                break;
            }
            case OpCode::Gemm: {
                auto& a = T(n.in[0]); auto& b = T(n.in[1]); auto& o = T(n.out[0]);
                const float alpha = n.floats[0], beta = n.floats[1];
                const int64_t M = n.p[0], K = n.p[1], N = n.p[2];
                float betaRun = 0.0f;
                if (n.in.size() > 2 && beta != 0.0f) {
                    const float* c = T(n.in[2]).data;
                    const int64_t s0 = n.sb[4], s1 = n.sb[5];
                    for (int64_t i = 0; i < M; ++i)
                        for (int64_t j = 0; j < N; ++j) o.data[i * N + j] = beta * c[i * s0 + j * s1];
                    betaRun = 1.0f;
                }
                const float* bm = n.packed ? n.packed : b.data;
                if (alpha == 1.0f) {
                    gemm(int(M), int(N), int(K), a.data, int(K), bm, int(N), o.data, int(N), betaRun != 0.0f);
                } else {
                    gemm(int(M), int(N), int(K), a.data, int(K), bm, int(N), scratch, int(N), false);
                    for (int64_t i = 0; i < M * N; ++i) o.data[i] = (betaRun != 0.0f ? o.data[i] : 0.0f) + alpha * scratch[i];
                }
                break;
            }
            case OpCode::LayerNorm: {
                auto& x = T(n.in[0]); auto& o = T(n.out[0]);
                const float* scale = T(n.in[1]).data;
                const float* bias = n.in.size() > 2 ? T(n.in[2]).data : nullptr;
                const float eps = n.floats[0];
                const int64_t rows = n.p[0], inner = n.p[1];
                for (int64_t r = 0; r < rows; ++r) {
                    const float* xi = x.data + r * inner;
                    float* oi = o.data + r * inner;
                    float mean = 0.0f;
                    for (int64_t k = 0; k < inner; ++k) mean += xi[k];
                    mean /= float(inner);
                    float var = 0.0f;
                    for (int64_t k = 0; k < inner; ++k) { const float d = xi[k] - mean; var += d * d; }
                    var /= float(inner);
                    const float inv = 1.0f / std::sqrt(var + eps);
                    for (int64_t k = 0; k < inner; ++k) oi[k] = (xi[k] - mean) * inv * scale[k] + (bias ? bias[k] : 0.0f);
                }
                break;
            }
            case OpCode::GRU: {
                const float* X = T(n.in[0]).data;
                const float* R = T(n.in[2]).data;
                const float* Bv = T(n.in[3]).data;
                const float* H0 = T(n.in[4]).data;
                float* Y = T(n.out[0]).data;
                float* Yh = T(n.out[1]).data;
                const int64_t Tn = n.p[0], I = n.p[1], H = n.p[2], D = n.p[3];
                float* xw = scratch;                 // [Tn, 3H]
                float* hr = xw + Tn * 3 * H;         // [3H]
                float* h = hr + 3 * H;               // [H]
                float* gates = h + H;                // [3H]
                for (int64_t d = 0; d < D; ++d) {
                    const float* Rd = R + d * 3 * H * H;
                    const float* Wb = Bv + d * 6 * H;
                    const float* Rb = Wb + 3 * H;
                    // xw = X * Wd^T + Wb
                    for (int64_t t = 0; t < Tn; ++t) std::memcpy(xw + t * 3 * H, Wb, size_t(3 * H) * sizeof(float));
                    gemm(int(Tn), int(3 * H), int(I), X, int(I), n.packed + d * I * 3 * H, int(3 * H), xw, int(3 * H), true);
                    std::memcpy(h, H0 + d * H, size_t(H) * sizeof(float));
                    const bool reverse = (n.ints[1] == 1) || (d == 1);
                    for (int64_t s = 0; s < Tn; ++s) {
                        const int64_t t = reverse ? Tn - 1 - s : s;
                        std::memcpy(hr, Rb, size_t(3 * H) * sizeof(float));
                        gemv(int(3 * H), int(H), Rd, int(H), h, hr, true);
                        const float* xt = xw + t * 3 * H;
                        float* zr = gates;                 // [2H]: z | r
                        float* nn = gates + 2 * H;         // [H]
                        for (int64_t k = 0; k < 2 * H; ++k) zr[k] = xt[k] + hr[k];
                        sigmoidv(zr, zr, int(2 * H));
                        for (int64_t k = 0; k < H; ++k) nn[k] = xt[2 * H + k] + zr[H + k] * hr[2 * H + k];
                        const int hn = int(H);
                        vvtanhf(nn, nn, &hn);
                        for (int64_t k = 0; k < H; ++k) h[k] = (1.0f - zr[k]) * nn[k] + zr[k] * h[k];
                        std::memcpy(Y + (t * D + d) * H, h, size_t(H) * sizeof(float));
                    }
                    std::memcpy(Yh + d * H, h, size_t(H) * sizeof(float));
                }
                break;
            }
        }
    }
}

} // namespace nf
