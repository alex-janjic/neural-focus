#!/usr/bin/env python3
"""Convert a static-shape streaming ONNX model into the Neural Focus `.nfm` format.

The .nfm format is consumed by the allocation-free C++ executor in src/inference/. The
converter does the heavy lifting offline so the native runtime stays small:

* runs ONNX shape inference and requires every tensor shape to be static,
* folds every node whose inputs are all constant,
* rewrites view ops (Reshape/Squeeze/Unsqueeze/Flatten/Identity) as zero-copy aliases,
* lowers Gather(scalar)/Split into strided Slice ops and Pow(x, 2) into Square,
* resolves all op attributes and constant operands (slice ranges, pads, axes...) into
  per-node integer/float parameter lists.

usage: convert_model.py in.onnx out.nfm
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
from onnx.reference import ReferenceEvaluator

# Keep in sync with the OpCode enum in src/inference/NeuralGraph.h
OPS = {
    "View": 0, "Add": 1, "Sub": 2, "Mul": 3, "Div": 4,
    "Sqrt": 10, "Log": 11, "Relu": 12, "Sigmoid": 13, "Tanh": 14, "Square": 15,
    "ReduceSum": 20, "Slice": 21, "Concat": 22, "Transpose": 23, "Pad": 24,
    "Conv": 30, "MatMul": 31, "Gemm": 32, "LayerNorm": 33, "GRU": 34,
}
KIND_ACT, KIND_CONST, KIND_INPUT, KIND_OUTPUT = 0, 1, 2, 3
MAGIC = b"NFM1"
VERSION = 1


def attrs_of(node) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class Converter:
    def __init__(self, model: onnx.ModelProto):
        model = shape_inference.infer_shapes(model, strict_mode=True)
        self.model = model
        g = model.graph
        self.shapes: dict[str, tuple[int, ...]] = {}
        for v in list(g.value_info) + list(g.input) + list(g.output):
            dims = []
            for d in v.type.tensor_type.shape.dim:
                if not d.HasField("dim_value"):
                    raise ValueError(f"dynamic dimension in {v.name}")
                dims.append(d.dim_value)
            self.shapes[v.name] = tuple(dims)
        self.consts: dict[str, np.ndarray] = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        for n in g.node:
            if n.op_type == "Constant":
                self.consts[n.output[0]] = numpy_helper.to_array(attrs_of(n)["value"])
        for k, v in self.consts.items():
            self.shapes[k] = tuple(v.shape)
        self.inputs = [i.name for i in g.input if i.name not in self.consts]
        self.outputs = [o.name for o in g.output]
        self.nodes: list[tuple[str, list[str], list[str], list[int], list[float]]] = []
        self.tmp = 0

    # ------------------------------------------------------------------ helpers
    def fresh(self, shape) -> str:
        self.tmp += 1
        name = f"__nf_tmp{self.tmp}"
        self.shapes[name] = tuple(shape)
        return name

    def const_val(self, name: str) -> np.ndarray:
        if name not in self.consts:
            raise ValueError(f"expected constant operand {name}")
        return self.consts[name]

    def fold(self, node) -> bool:
        if node.op_type == "Constant":
            return True
        ins = [i for i in node.input if i]
        if not all(i in self.consts for i in ins):
            return False
        graph = helper.make_graph(
            [node], "fold",
            [helper.make_tensor_value_info(i, helper.np_dtype_to_tensor_dtype(self.consts[i].dtype), self.consts[i].shape) for i in ins],
            [helper.make_tensor_value_info(o, onnx.TensorProto.UNDEFINED, None) for o in node.output])
        m = helper.make_model(graph, opset_imports=self.model.opset_import)
        res = ReferenceEvaluator(m).run(None, {i: self.consts[i] for i in ins})
        for o, r in zip(node.output, res):
            self.consts[o] = np.asarray(r)
            self.shapes[o] = tuple(np.asarray(r).shape)
        return True

    def emit(self, op, ins, outs, ints=(), floats=()):
        for t in list(ins) + list(outs):
            if t not in self.shapes:
                raise ValueError(f"no shape for {t}")
        self.nodes.append((op, list(ins), list(outs), [int(v) for v in ints], [float(v) for v in floats]))

    def emit_slice(self, x: str, out: str, starts, ends, steps):
        # fully resolved per-axis (start, end, step); always rank == rank(x)
        ints = []
        for s, e, st in zip(starts, ends, steps):
            ints += [s, e, st]
        self.emit("Slice", [x], [out], ints)

    # ------------------------------------------------------------------ lowering
    def convert(self):
        for node in self.model.graph.node:
            if self.fold(node):
                continue
            op = node.op_type
            a = attrs_of(node)
            ins = list(node.input)
            outs = list(node.output)
            x = ins[0]
            if op in ("Reshape", "Squeeze", "Unsqueeze", "Flatten", "Identity"):
                if np.prod(self.shapes[x]) != np.prod(self.shapes[outs[0]]):
                    raise ValueError(f"view size mismatch at {outs[0]}")
                self.emit("View", [x], outs)
            elif op in ("Add", "Sub", "Mul", "Div"):
                self.emit(op, ins, outs)
            elif op in ("Sqrt", "Log", "Relu", "Sigmoid", "Tanh"):
                self.emit(op, [x], outs)
            elif op == "Pow":
                e = self.const_val(ins[1])
                if e.size != 1 or float(e) != 2.0:
                    raise ValueError("only Pow(x, 2) supported")
                self.emit("Square", [x], outs)
            elif op == "ReduceSum":
                axes = self.const_val(ins[1]).reshape(-1).tolist() if len(ins) > 1 and ins[1] else list(range(len(self.shapes[x])))
                r = len(self.shapes[x])
                axes = sorted(ax % r for ax in axes)
                keep = int(a.get("keepdims", 1))
                # emit as keepdims reduction into a temp, then view if needed
                kshape = tuple(1 if i in axes else d for i, d in enumerate(self.shapes[x]))
                if keep:
                    self.emit("ReduceSum", [x], outs, axes)
                else:
                    t = self.fresh(kshape)
                    self.emit("ReduceSum", [x], [t], axes)
                    self.emit("View", [t], outs)
            elif op == "Gather":
                idx = self.const_val(ins[1])
                axis = int(a.get("axis", 0))
                shp = self.shapes[x]
                axis %= len(shp)
                if idx.ndim != 0:
                    raise ValueError("only scalar Gather supported")
                i = int(idx) % shp[axis]
                kshape = tuple(1 if k == axis else d for k, d in enumerate(shp))
                t = self.fresh(kshape)
                starts = [0] * len(shp); ends = list(shp); steps = [1] * len(shp)
                starts[axis] = i; ends[axis] = i + 1
                self.emit_slice(x, t, starts, ends, steps)
                self.emit("View", [t], outs)
            elif op == "Slice":
                shp = self.shapes[x]
                r = len(shp)
                st = self.const_val(ins[1]).reshape(-1).tolist()
                en = self.const_val(ins[2]).reshape(-1).tolist()
                axes = self.const_val(ins[3]).reshape(-1).tolist() if len(ins) > 3 and ins[3] else list(range(len(st)))
                steps_ = self.const_val(ins[4]).reshape(-1).tolist() if len(ins) > 4 and ins[4] else [1] * len(st)
                starts = [0] * r; ends = list(shp); steps = [1] * r
                for s, e, ax, stp in zip(st, en, axes, steps_):
                    ax %= r
                    if stp != 1:
                        raise ValueError("only unit-step Slice supported")
                    d = shp[ax]
                    s = s + d if s < 0 else s
                    e = e + d if e < 0 else e
                    s = min(max(s, 0), d); e = min(max(e, 0), d)
                    starts[ax], ends[ax], steps[ax] = s, e, stp
                exp = tuple(e - s for s, e in zip(starts, ends))
                if exp != self.shapes[outs[0]]:
                    raise ValueError(f"slice shape mismatch at {outs[0]}: {exp} vs {self.shapes[outs[0]]}")
                self.emit_slice(x, outs[0], starts, ends, steps)
            elif op == "Split":
                shp = self.shapes[x]
                axis = int(a.get("axis", 0)) % len(shp)
                sizes = self.const_val(ins[1]).reshape(-1).tolist() if len(ins) > 1 and ins[1] else [self.shapes[o][axis] for o in outs]
                off = 0
                for o, sz in zip(outs, sizes):
                    starts = [0] * len(shp); ends = list(shp); steps = [1] * len(shp)
                    starts[axis] = off; ends[axis] = off + sz
                    self.emit_slice(x, o, starts, ends, steps)
                    off += sz
            elif op == "Concat":
                axis = int(a["axis"]) % len(self.shapes[outs[0]])
                self.emit("Concat", ins, outs, [axis])
            elif op == "Transpose":
                perm = list(a.get("perm", reversed(range(len(self.shapes[x])))))
                self.emit("Transpose", [x], outs, perm)
            elif op == "Pad":
                if a.get("mode", b"constant") not in (b"reflect", "reflect", b"constant", "constant"):
                    raise ValueError("unsupported pad mode")
                mode = a.get("mode", b"constant")
                mode = mode.decode() if isinstance(mode, bytes) else mode
                pads = self.const_val(ins[1]).reshape(-1).tolist()
                cval = float(self.const_val(ins[2])) if len(ins) > 2 and ins[2] else 0.0
                if len(ins) > 3 and ins[3]:
                    raise ValueError("Pad axes input unsupported")
                self.emit("Pad", [x], outs, [1 if mode == "reflect" else 0] + pads, [cval])
            elif op == "Conv":
                w = self.shapes[ins[1]]
                if len(w) != 4:
                    raise ValueError("only 2-D Conv supported")
                ks = a.get("kernel_shape", w[2:])
                st = a.get("strides", [1, 1]); dl = a.get("dilations", [1, 1]); pd = a.get("pads", [0, 0, 0, 0])
                if a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
                    raise ValueError("auto_pad unsupported")
                cins = ins[:2] + ([ins[2]] if len(ins) > 2 and ins[2] else [])
                self.emit("Conv", cins, outs, [int(a.get("group", 1)), ks[0], ks[1], st[0], st[1], dl[0], dl[1], pd[0], pd[1], pd[2], pd[3]])
            elif op == "MatMul":
                self.emit("MatMul", ins, outs)
            elif op == "Gemm":
                ta, tb = int(a.get("transA", 0)), int(a.get("transB", 0))
                self.emit("Gemm", [i for i in ins if i], outs, [ta, tb], [a.get("alpha", 1.0), a.get("beta", 1.0)])
            elif op == "LayerNormalization":
                axis = int(a.get("axis", -1)) % len(self.shapes[x])
                if len(outs) > 1 and any(outs[1:]):
                    raise ValueError("LayerNorm extra outputs unsupported")
                self.emit("LayerNorm", [i for i in ins if i], outs[:1], [axis], [a.get("epsilon", 1e-5)])
            elif op == "GRU":
                if "clip" in a:
                    raise ValueError("GRU clip attribute unsupported")
                if int(a.get("linear_before_reset", 0)) != 1:
                    raise ValueError("GRU requires linear_before_reset=1")
                if a.get("activations") not in (None, [b"Sigmoid", b"Tanh"] * 2, [b"Sigmoid", b"Tanh"]):
                    raise ValueError("custom GRU activations unsupported")
                if len(ins) > 4 and ins[4]:
                    raise ValueError("GRU sequence_lens unsupported")
                d = a.get("direction", b"forward")
                d = d.decode() if isinstance(d, bytes) else d
                dirs = {"forward": 0, "reverse": 1, "bidirectional": 2}[d]
                gi = [ins[0], ins[1], ins[2], ins[3] if len(ins) > 3 and ins[3] else "", ins[5] if len(ins) > 5 and ins[5] else ""]
                if not gi[3] or not gi[4]:
                    raise ValueError("GRU requires bias and initial_h")
                go = [o if o else self.fresh(self._gru_out_shape(ins, i, int(a["hidden_size"]), dirs)) for i, o in enumerate(outs + [""] * (2 - len(outs)))]
                self.emit("GRU", gi, go, [int(a["hidden_size"]), dirs, int(a.get("layout", 0))])
            else:
                raise ValueError(f"unsupported op {op}")

    def _gru_out_shape(self, ins, i, h, dirs):
        T = self.shapes[ins[0]][0]
        D = 2 if dirs == 2 else 1
        return (T, D, 1, h) if i == 0 else (D, 1, h)

    # ------------------------------------------------------------------ writer
    def write(self, path: Path, meta: dict):
        used = set()
        for op, ins, outs, _, _ in self.nodes:
            used.update(ins); used.update(outs)
        used.update(self.inputs); used.update(self.outputs)
        # outputs that are pure constants are unsupported
        for o in self.outputs:
            if o in self.consts:
                raise ValueError(f"constant model output {o}")
        names = [n for n in self.inputs] + sorted(n for n in used if n not in self.inputs)
        index = {n: i for i, n in enumerate(names)}
        blob = bytearray()
        tensors = []
        for n in names:
            if n in self.inputs:
                kind = KIND_INPUT
            elif n in self.outputs:
                kind = KIND_OUTPUT
            elif n in self.consts:
                kind = KIND_CONST
            else:
                kind = KIND_ACT
            shp = self.shapes[n]
            off = 0
            if kind == KIND_CONST:
                arr = np.ascontiguousarray(self.consts[n], dtype=np.float32)
                while len(blob) % 64:
                    blob.append(0)
                off = len(blob)
                blob += arr.tobytes()
            tensors.append((n, kind, shp, off))

        meta = dict(meta)
        meta["inputs"] = self.inputs
        meta["outputs"] = self.outputs
        mj = json.dumps(meta).encode()
        out = bytearray()
        out += MAGIC + struct.pack("<I", VERSION)
        out += struct.pack("<I", len(mj)) + mj
        out += struct.pack("<I", len(tensors))
        for n, kind, shp, off in tensors:
            nb = n.encode()
            out += struct.pack("<I", len(nb)) + nb + struct.pack("<BB", kind, len(shp))
            out += struct.pack(f"<{len(shp)}q", *shp)
            out += struct.pack("<Q", off)
        out += struct.pack("<I", len(self.nodes))
        for op, ins, outs, ints, floats in self.nodes:
            out += struct.pack("<HBB", OPS[op], len(ins), len(outs))
            out += struct.pack(f"<{len(ins)}i", *[index[i] if i else -1 for i in ins])
            out += struct.pack(f"<{len(outs)}i", *[index[o] for o in outs])
            out += struct.pack("<I", len(ints)) + struct.pack(f"<{len(ints)}q", *ints)
            out += struct.pack("<I", len(floats)) + struct.pack(f"<{len(floats)}f", *floats)
        while len(out) % 64:
            out.append(0)
        out += struct.pack("<Q", len(blob))
        while len(out) % 64:
            out.append(0)
        out += blob
        path.write_bytes(bytes(out))
        return len(tensors), len(self.nodes), len(blob)


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(argv[1]), Path(argv[2])
    model = onnx.load(str(src))
    meta = {p.key: p.value for p in model.metadata_props}
    conv = Converter(model)
    conv.convert()
    nt, nn, nb = conv.write(dst, meta)
    print(f"{dst.name}: {nt} tensors, {nn} nodes, {nb / 1e6:.2f} MB weights")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
