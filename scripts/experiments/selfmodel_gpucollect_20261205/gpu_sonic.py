"""GPU-batched SONIC v1.1 controller: Encoder + Decoder + kPlanner + Policy state.

Loads weights directly from the shipped ONNX files:
  - model_encoder.onnx (teleop branch: 5-layer SiLU MLP + FSQ quantizer)
  - model_decoder.onnx (9-layer SiLU MLP)
  - planner_sonic.onnx (MMM Transformer + VQ-VAE decoder, compiled from ONNX DAG
    into a constant-folded, vmap-batched PyTorch GPU module)

No extra dependencies beyond torch + numpy (uses lightweight ONNX protobuf wire parser).
"""

from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from locomani.backends.sonic.sonic_decoder import (
    ACTION_SCALE,
    DEFAULT_ANGLES,
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
)
from locomani.backends.sonic_onnx import runtime as S


# ======================================================================================
# Lightweight ONNX protobuf wire parser (zero external `onnx` package needed)
# ======================================================================================
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos, n = 0, len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        f, w = tag >> 3, tag & 7
        if w == 0:
            v, pos = _read_varint(buf, pos)
        elif w == 1:
            v = buf[pos : pos + 8]
            pos += 8
        elif w == 2:
            ln, pos = _read_varint(buf, pos)
            v = buf[pos : pos + ln]
            pos += ln
        elif w == 5:
            v = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {w}")
        yield f, w, v


_ONNX_DTYPE = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    5: np.int16,
    6: np.int32,
    7: np.int64,
    9: np.bool_,
    10: np.float16,
    11: np.float64,
}

_ONNX_TO_TORCH_DTYPE = {
    1: torch.float32,
    2: torch.uint8,
    3: torch.int8,
    5: torch.int16,
    6: torch.int32,
    7: torch.int64,
    9: torch.bool,
    10: torch.float16,
    11: torch.float64,
}


def _signed(v: int, bits: int = 64) -> int:
    return v if v < (1 << (bits - 1)) else v - (1 << bits)


def _parse_tensor_proto(buf: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    dtype = 1
    name = ""
    raw = b""
    fdata: list[float] = []
    ddata: list[float] = []
    i32: list[int] = []
    i64: list[int] = []
    for f, w, v in _iter_fields(buf):
        if f == 1:
            if w == 0:
                dims.append(v)
            elif w == 2:
                p = 0
                while p < len(v):
                    d, p = _read_varint(v, p)
                    dims.append(d)
        elif f == 2:
            dtype = v
        elif f == 4:
            if w == 5:
                fdata.append(struct.unpack("<f", v)[0])
            elif w == 2:
                fdata.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif f == 5:
            if w == 0:
                i32.append(_signed(v, 32))
            elif w == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    i32.append(_signed(x, 32))
        elif f == 7:
            if w == 0:
                i64.append(_signed(v, 64))
            elif w == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    i64.append(_signed(x, 64))
        elif f == 8:
            name = v.decode("utf-8")
        elif f == 9:
            raw = v
        elif f == 10:
            if w == 1:
                ddata.append(struct.unpack("<d", v)[0])
            elif w == 2:
                ddata.extend(struct.unpack(f"<{len(v) // 8}d", v))
    np_dt = _ONNX_DTYPE[dtype]
    if raw:
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(dims)
    elif fdata:
        arr = np.array(fdata, dtype=np_dt).reshape(dims)
    elif ddata:
        arr = np.array(ddata, dtype=np_dt).reshape(dims)
    elif i64:
        arr = np.array(i64, dtype=np_dt).reshape(dims)
    elif i32:
        arr = np.array(i32, dtype=np_dt).reshape(dims)
    else:
        arr = np.empty(dims, dtype=np_dt)
    return name, arr


def _parse_attr_proto(buf: bytes) -> tuple[str, Any]:
    name = ""
    atype = 0
    fval = 0.0
    ival = 0
    sval = ""
    tval = None
    floats: list[float] = []
    ints: list[int] = []
    for f, w, v in _iter_fields(buf):
        if f == 1:
            name = v.decode("utf-8")
        elif f == 2:
            fval = struct.unpack("<f", v)[0]
        elif f == 3:
            ival = _signed(v, 64)
        elif f == 4:
            sval = v.decode("utf-8")
        elif f == 5:
            _, tval = _parse_tensor_proto(v)
        elif f == 7:
            if w == 5:
                floats.append(struct.unpack("<f", v)[0])
            elif w == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif f == 8:
            if w == 0:
                ints.append(_signed(v, 64))
            elif w == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    ints.append(_signed(x, 64))
        elif f == 20:
            atype = v
    if atype == 1:
        return name, fval
    if atype == 2:
        return name, ival
    if atype == 3:
        return name, sval
    if atype == 4:
        return name, tval
    if atype == 6:
        return name, floats
    if atype == 7:
        return name, ints
    return name, None


def parse_onnx_graph(path: str):
    """Parse ONNX file into (inputs, outputs, initializers, nodes)."""
    data = open(path, "rb").read()
    gb = None
    for f, w, v in _iter_fields(data):
        if f == 7 and w == 2:
            gb = v
            break
    assert gb is not None, f"No GraphProto in {path}"
    inputs: list[str] = []
    outputs: list[str] = []
    inits: dict[str, np.ndarray] = {}
    nodes: list[tuple[str, str, list[str], list[str], dict[str, Any]]] = []
    for f, w, v in _iter_fields(gb):
        if f == 1 and w == 2:
            op, name, ins, outs, attrs = "", "", [], [], {}
            for nf, nw, nv in _iter_fields(v):
                if nf == 1:
                    ins.append(nv.decode("utf-8"))
                elif nf == 2:
                    outs.append(nv.decode("utf-8"))
                elif nf == 3:
                    name = nv.decode("utf-8")
                elif nf == 4:
                    op = nv.decode("utf-8")
                elif nf == 5:
                    ak, av = _parse_attr_proto(nv)
                    attrs[ak] = av
            nodes.append((op, name, ins, outs, attrs))
        elif f == 5 and w == 2:
            tname, arr = _parse_tensor_proto(v)
            inits[tname] = arr
        elif f == 11 and w == 2:
            for tf, tw, tv in _iter_fields(v):
                if tf == 1:
                    inputs.append(tv.decode("utf-8"))
        elif f == 12 and w == 2:
            for tf, tw, tv in _iter_fields(v):
                if tf == 1:
                    outputs.append(tv.decode("utf-8"))
    # Exclude initializers that also appear in graph.input
    inputs = [i for i in inputs if i not in inits]
    return inputs, outputs, inits, nodes


# ======================================================================================
# 1. Batched GPU Encoder (teleop mode) + Decoder
# ======================================================================================
class SonicEncDecGPU(nn.Module):
    """Exact GPU PyTorch implementation of SONIC v1.1 teleop encoder + g1_dyn decoder."""

    def __init__(self, policy_dir: str, device: torch.device,
                 enc_dtype: torch.dtype = torch.float32, dec_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.device = device
        self.enc_dtype = enc_dtype
        self.dec_dtype = dec_dtype

        # --- Encoder (teleop branch + FSQ quantizer_1) ---
        _, _, enc_inits, enc_nodes = parse_onnx_graph(f"{policy_dir}/model_encoder.onnx")
        enc_layers = []
        for idx in (0, 2, 4, 6, 8):
            w = torch.from_numpy(enc_inits[f"module.encoders.teleop.module.{idx}.weight"])
            b = torch.from_numpy(enc_inits[f"module.encoders.teleop.module.{idx}.bias"])
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            enc_layers.append(lin)
            if idx != 8:
                enc_layers.append(nn.SiLU())
        self.teleop_enc = nn.Sequential(*enc_layers).to(device=device, dtype=enc_dtype)

        # Extract exact FSQ constants from /quantizer_1/Constant_{1,2,3,4}
        qconsts = {}
        for op, name, ins, outs, attrs in enc_nodes:
            if op == "Constant" and "quantizer_1/Constant_" in name:
                qconsts[name] = attrs["value"]
        self.register_buffer("fsq_c1", torch.from_numpy(qconsts["/quantizer_1/Constant_1"]).to(device=device, dtype=torch.float32))
        self.register_buffer("fsq_c2", torch.from_numpy(qconsts["/quantizer_1/Constant_2"]).to(device=device, dtype=torch.float32))
        self.register_buffer("fsq_c3", torch.from_numpy(qconsts["/quantizer_1/Constant_3"]).to(device=device, dtype=torch.float32))
        self.register_buffer("fsq_c4", torch.from_numpy(qconsts["/quantizer_1/Constant_4"]).to(device=device, dtype=torch.float32))

        # --- Decoder (g1_dyn 9-layer SiLU MLP) ---
        _, _, dec_inits, dec_nodes = parse_onnx_graph(f"{policy_dir}/model_decoder.onnx")
        mm_weights = {}
        for op, name, ins, outs, attrs in dec_nodes:
            if op == "MatMul" and "/g1_dyn/module/module." in name:
                idx = int(name.split("module.")[1].split("/")[0])
                mm_weights[idx] = dec_inits[ins[1]]
        dec_layers = []
        for idx in (0, 2, 4, 6, 8, 10, 12, 14, 16):
            w = torch.from_numpy(mm_weights[idx].T.copy())  # [out, in]
            b = torch.from_numpy(dec_inits[f"module.decoders.g1_dyn.module.{idx}.bias"])
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            dec_layers.append(lin)
            if idx != 16:
                dec_layers.append(nn.SiLU())
        self.decoder = nn.Sequential(*dec_layers).to(device=device, dtype=dec_dtype)
        self.eval()

    @torch.no_grad()
    def encode_teleop(self, teleop_x: torch.Tensor) -> torch.Tensor:
        """teleop_x: [B, 267] = [lower_q(120), lower_dq(120), vr_pos(9), vr_quat(12), anchor_rot6(6)] -> [B, 64] fp32."""
        z = self.teleop_enc(teleop_x.to(self.enc_dtype)).float()
        z = z.view(-1, 2, 32)
        q = torch.round(torch.tanh(z + self.fsq_c1) * self.fsq_c2 - self.fsq_c3) / self.fsq_c4
        return q.reshape(-1, 64)

    @torch.no_grad()
    def decode(self, token: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """token: [B, 64], proprio: [B, 930] -> action [B, 29] fp32."""
        x = torch.cat([token, proprio], dim=-1).to(self.dec_dtype)
        return self.decoder(x).float()

    @torch.no_grad()
    def forward(self, teleop_x: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.encode_teleop(teleop_x)
        act = self.decode(tok, proprio)
        return tok, act


# ======================================================================================
# 2. Batched GPU kPlanner (ONNX DAG -> Constant-Folded -> vmap PyTorch GPU executor)
# ======================================================================================
def _to_int_list(t: torch.Tensor) -> list[int]:
    return [int(x) for x in t.reshape(-1).tolist()]


def _onnx_scatter_nd(data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor) -> torch.Tensor:
    """vmap-safe ONNX ScatterND implementation."""
    K = indices.shape[-1]
    idx_shape = indices.shape[:-1]
    data_shape = data.shape
    tail_shape = data_shape[K:]
    # Compute flat index across first K dims
    strides = []
    s = 1
    for d in reversed(data_shape[:K]):
        strides.append(s)
        s *= d
    strides.reverse()
    idx = indices.long()
    # Handle possible negative indices
    for j in range(K):
        idx_j = idx[..., j]
        # clamp negative via where (vmap-safe)
        idx_j = torch.where(idx_j < 0, idx_j + data_shape[j], idx_j)
        if j == 0:
            flat_idx = idx_j * strides[0]
        else:
            flat_idx = flat_idx + idx_j * strides[j]
    M = 1
    for d in data_shape[:K]:
        M *= d
    flat_idx = flat_idx.reshape(-1)
    flat_data = data.reshape(M, *tail_shape)
    flat_upd = updates.reshape(-1, *tail_shape).to(data.dtype)
    # Expand index to match tail dims for torch.scatter (100% vmap-safe!)
    view_shape = [flat_idx.shape[0]] + [1] * len(tail_shape)
    exp_idx = flat_idx.reshape(view_shape).expand(flat_upd.shape)
    out = flat_data.scatter(0, exp_idx, flat_upd)
    return out.reshape(data_shape)


def _onnx_pad_constant(x: torch.Tensor, pads: list[int], val: float) -> torch.Tensor:
    # ONNX pads: [x0_begin, x1_begin, ..., x0_end, x1_end, ...]
    # torch.nn.functional.pad expects reversed dim order: (last_begin, last_end, ..., first_begin, first_end)
    ndim = x.ndim
    t_pads = []
    for d in range(ndim - 1, -1, -1):
        t_pads.append(pads[d])
        t_pads.append(pads[d + ndim])
    return F.pad(x, t_pads, mode="constant", value=val)


def _eval_op(op: str, ins: list[torch.Tensor | None], attrs: dict[str, Any], static_meta: dict | None = None,
             heavy_dtype: torch.dtype | None = None) -> list[torch.Tensor]:
    """Execute one ONNX op in PyTorch (vmap-safe when static_meta provides integer shapes/axes)."""
    if op == "Identity":
        return [ins[0]]
    if op == "Cast":
        return [ins[0].to(_ONNX_TO_TORCH_DTYPE[attrs["to"]])]
    if op == "Add":
        return [ins[0] + ins[1]]
    if op == "Sub":
        return [ins[0] - ins[1]]
    if op == "Mul":
        return [ins[0] * ins[1]]
    if op == "Div":
        a, b = ins[0], ins[1]
        if not a.is_floating_point() and not b.is_floating_point():
            return [torch.div(a, b, rounding_mode="trunc")]
        return [a / b]
    if op == "Pow":
        return [torch.pow(ins[0], ins[1])]
    if op == "Sqrt":
        return [torch.sqrt(ins[0])]
    if op == "Reciprocal":
        return [torch.reciprocal(ins[0])]
    if op == "Neg":
        return [-ins[0]]
    if op == "Abs":
        return [torch.abs(ins[0])]
    if op == "Floor":
        return [torch.floor(ins[0])]
    if op == "Cos":
        return [torch.cos(ins[0])]
    if op == "Sin":
        return [torch.sin(ins[0])]
    if op == "Atan":
        return [torch.atan(ins[0])]
    if op == "Relu":
        return [F.relu(ins[0])]
    if op == "LeakyRelu":
        return [F.leaky_relu(ins[0], negative_slope=attrs.get("alpha", 0.01))]
    if op == "Clip":
        x = ins[0]
        lo = ins[1] if len(ins) > 1 and ins[1] is not None else None
        hi = ins[2] if len(ins) > 2 and ins[2] is not None else None
        if lo is not None and hi is not None:
            return [torch.clamp(x, min=lo, max=hi)]
        if lo is not None:
            return [torch.clamp(x, min=lo)]
        if hi is not None:
            return [torch.clamp(x, max=hi)]
        return [x]
    if op == "Min":
        out = ins[0]
        for t in ins[1:]:
            out = torch.minimum(out, t)
        return [out]
    if op == "Max":
        out = ins[0]
        for t in ins[1:]:
            out = torch.maximum(out, t)
        return [out]
    if op == "Equal":
        return [ins[0] == ins[1]]
    if op == "Greater":
        return [ins[0] > ins[1]]
    if op == "GreaterOrEqual":
        return [ins[0] >= ins[1]]
    if op == "Less":
        return [ins[0] < ins[1]]
    if op == "LessOrEqual":
        return [ins[0] <= ins[1]]
    if op == "And":
        return [torch.logical_and(ins[0], ins[1])]
    if op == "Or":
        return [torch.logical_or(ins[0], ins[1])]
    if op == "Not":
        return [torch.logical_not(ins[0])]
    if op == "IsNaN":
        return [torch.isnan(ins[0])]
    if op == "Where":
        return [torch.where(ins[0], ins[1], ins[2])]
    if op == "Mod":
        if attrs.get("fmod", 0) == 1:
            return [torch.fmod(ins[0], ins[1])]
        return [torch.remainder(ins[0], ins[1])]
    if op == "MatMul":
        a, b = ins[0], ins[1]
        if heavy_dtype is not None and a.is_floating_point():
            a_c = a if a.dtype == heavy_dtype else a.to(heavy_dtype)
            b_c = b if b.dtype == heavy_dtype else b.to(heavy_dtype)
            return [torch.matmul(a_c, b_c).float()]
        return [torch.matmul(a, b)]
    if op == "Gemm":
        a, b = ins[0], ins[1]
        c = ins[2] if len(ins) > 2 else None
        alpha = attrs.get("alpha", 1.0)
        beta = attrs.get("beta", 1.0)
        if attrs.get("transA", 0):
            a = a.transpose(-1, -2)
        if attrs.get("transB", 0):
            b = b.transpose(-1, -2)
        if heavy_dtype is not None and a.is_floating_point():
            a_c = a if a.dtype == heavy_dtype else a.to(heavy_dtype)
            b_c = b if b.dtype == heavy_dtype else b.to(heavy_dtype)
            y = torch.matmul(a_c, b_c).float() * alpha
        else:
            y = torch.matmul(a, b) * alpha
        if c is not None:
            y = y + beta * c
        return [y]
    if op == "Conv":
        x, w = ins[0], ins[1]
        b = ins[2] if len(ins) > 2 else None
        strides = attrs.get("strides", [1] * (x.ndim - 2))
        dilations = attrs.get("dilations", [1] * (x.ndim - 2))
        groups = attrs.get("group", 1)
        pads = attrs.get("pads", [0] * (2 * (x.ndim - 2)))
        nd = x.ndim - 2
        if nd == 1:
            if pads[0] != pads[1]:
                x = F.pad(x, (pads[0], pads[1]))
                pad_arg = 0
            else:
                pad_arg = pads[0]
            if heavy_dtype is not None:
                x_c = x if x.dtype == heavy_dtype else x.to(heavy_dtype)
                w_c = w if w.dtype == heavy_dtype else w.to(heavy_dtype)
                b_c = None if b is None else (b if b.dtype == heavy_dtype else b.to(heavy_dtype))
                y = F.conv1d(x_c, w_c, b_c,
                             stride=strides[0], padding=pad_arg, dilation=dilations[0], groups=groups).float()
            else:
                y = F.conv1d(x, w, b, stride=strides[0], padding=pad_arg, dilation=dilations[0], groups=groups)
            return [y]
        raise NotImplementedError(f"Conv nd={nd}")
    if op == "LayerNormalization":
        x, scale = ins[0], ins[1]
        bias = ins[2] if len(ins) > 2 else None
        axis = attrs.get("axis", -1)
        if axis < 0:
            axis += x.ndim
        norm_shape = tuple(x.shape[axis:])
        eps = attrs.get("epsilon", 1e-5)
        y = F.layer_norm(x, norm_shape, scale, bias, eps=eps)
        return [y]
    if op == "Softmax":
        return [F.softmax(ins[0], dim=attrs.get("axis", -1))]
    if op == "Transpose":
        perm = attrs.get("perm")
        if not perm:
            perm = list(reversed(range(ins[0].ndim)))
        return [ins[0].permute(*perm)]
    if op == "Concat":
        return [torch.cat(ins, dim=attrs["axis"])]
    if op == "Flatten":
        axis = attrs.get("axis", 1)
        x = ins[0]
        if axis < 0:
            axis += x.ndim
        d0 = 1
        for d in x.shape[:axis]:
            d0 *= d
        return [x.reshape(d0, -1)]
    if op == "Reshape":
        shape = static_meta["shape"] if static_meta is not None else _to_int_list(ins[1])
        x = ins[0]
        # Handle ONNX 0 meaning copy dim (when allowzero == 0)
        if attrs.get("allowzero", 0) == 0 and 0 in shape:
            shape = [x.shape[i] if s == 0 else s for i, s in enumerate(shape)]
        return [x.reshape(shape)]
    if op == "Unsqueeze":
        axes = static_meta["axes"] if static_meta is not None else _to_int_list(ins[1])
        x = ins[0]
        out_ndim = x.ndim + len(axes)
        norm_axes = sorted([a + out_ndim if a < 0 else a for a in axes])
        for a in norm_axes:
            x = x.unsqueeze(a)
        return [x]
    if op == "Squeeze":
        x = ins[0]
        if static_meta is not None:
            axes = static_meta["axes"]
        elif len(ins) > 1 and ins[1] is not None:
            axes = _to_int_list(ins[1])
        else:
            axes = None
        if axes is None:
            return [x.squeeze()]
        norm_axes = sorted([a + x.ndim if a < 0 else a for a in axes], reverse=True)
        for a in norm_axes:
            x = x.squeeze(a)
        return [x]
    if op == "Expand":
        shape = static_meta["shape"] if static_meta is not None else _to_int_list(ins[1])
        x = ins[0]
        # ONNX Expand broadcasts x against shape (numpy broadcast_to semantics)
        x_sh = list(x.shape)
        if len(x_sh) < len(shape):
            x = x.reshape([1] * (len(shape) - len(x_sh)) + x_sh)
        elif len(shape) < len(x_sh):
            shape = [1] * (len(x_sh) - len(shape)) + shape
        out_sh = [max(a, b) for a, b in zip(x.shape, shape)]
        return [x.expand(out_sh)]
    if op == "Tile":
        reps = static_meta["reps"] if static_meta is not None else _to_int_list(ins[1])
        return [ins[0].repeat(*reps)]
    if op == "Slice":
        x = ins[0]
        if static_meta is not None:
            slices = static_meta["slices"]
        else:
            starts = _to_int_list(ins[1])
            ends = _to_int_list(ins[2])
            axes = _to_int_list(ins[3]) if len(ins) > 3 and ins[3] is not None else list(range(len(starts)))
            steps = _to_int_list(ins[4]) if len(ins) > 4 and ins[4] is not None else [1] * len(starts)
            slices = [slice(None)] * x.ndim
            for s, e, a, st in zip(starts, ends, axes, steps):
                a = a + x.ndim if a < 0 else a
                n = x.shape[a]
                # clamp large sentinel ends
                if st > 0:
                    s = max(0, s + n if s < 0 else s)
                    e = min(n, e + n if e < 0 else e)
                else:
                    s = min(n - 1, s + n if s < 0 else s)
                    e = None if e < -n else (e + n if e < 0 else e)
                slices[a] = slice(s, e, st)
            slices = tuple(slices)
        # PyTorch doesn't support negative step in slice directly -> flip if needed
        y = x
        neg_idx = static_meta.get("neg_idx", {}) if static_meta is not None else {}
        for a, sl in enumerate(slices):
            if sl.step is not None and sl.step < 0:
                idx = neg_idx[a] if a in neg_idx else torch.tensor(list(range(x.shape[a]))[sl], dtype=torch.long, device=x.device)
                y = torch.index_select(y, a, idx)
            elif sl != slice(None):
                full_sl = [slice(None)] * y.ndim
                full_sl[a] = sl
                y = y[tuple(full_sl)]
        return [y]
    if op == "Gather":
        x, idx = ins[0], ins[1].long()
        axis = attrs.get("axis", 0)
        if axis < 0:
            axis += x.ndim
        # Handle negative indices
        idx = torch.where(idx < 0, idx + x.shape[axis], idx)
        if idx.ndim == 0:
            # vmap-safe scalar gather: index_select then squeeze
            y = torch.index_select(x, axis, idx.reshape(1)).squeeze(axis)
            return [y]
        flat = torch.index_select(x, axis, idx.reshape(-1))
        out_sh = list(x.shape[:axis]) + list(idx.shape) + list(x.shape[axis + 1 :])
        return [flat.reshape(out_sh)]
    if op == "GatherElements":
        axis = attrs.get("axis", 0)
        x, idx = ins[0], ins[1].long()
        if axis < 0:
            axis += x.ndim
        idx = torch.where(idx < 0, idx + x.shape[axis], idx)
        return [torch.gather(x, axis, idx)]
    if op == "ScatterElements":
        axis = attrs.get("axis", 0)
        x, idx, upd = ins[0], ins[1].long(), ins[2]
        if axis < 0:
            axis += x.ndim
        idx = torch.where(idx < 0, idx + x.shape[axis], idx)
        return [x.scatter(axis, idx, upd.to(x.dtype))]
    if op == "ScatterND":
        return [_onnx_scatter_nd(ins[0], ins[1], ins[2])]
    if op == "Split":
        axis = attrs.get("axis", 0)
        x = ins[0]
        if static_meta is not None:
            sizes = static_meta["sizes"]
        elif len(ins) > 1 and ins[1] is not None:
            sizes = _to_int_list(ins[1])
        else:
            raise ValueError("Split needs sizes or num_outputs")
        return list(torch.split(x, sizes, dim=axis))
    if op == "ReduceSum":
        x = ins[0]
        keepdims = bool(attrs.get("keepdims", 1))
        if static_meta is not None:
            axes = static_meta["axes"]
        elif len(ins) > 1 and ins[1] is not None:
            axes = _to_int_list(ins[1])
        else:
            axes = None
        if axes is None:
            return [x.sum(keepdim=keepdims)]
        return [x.sum(dim=axes, keepdim=keepdims)]
    if op == "ReduceL2":
        x = ins[0]
        axes = attrs.get("axes", None)
        keepdims = bool(attrs.get("keepdims", 1))
        return [torch.linalg.vector_norm(x, ord=2, dim=axes, keepdim=keepdims)]
    if op == "ArgMax":
        axis = attrs.get("axis", 0)
        keepdims = bool(attrs.get("keepdims", 1))
        return [torch.argmax(ins[0], dim=axis, keepdim=keepdims)]
    if op == "ArgMin":
        axis = attrs.get("axis", 0)
        keepdims = bool(attrs.get("keepdims", 1))
        return [torch.argmin(ins[0], dim=axis, keepdim=keepdims)]
    if op == "TopK":
        k = static_meta["k"] if static_meta is not None else int(ins[1].item())
        axis = attrs.get("axis", -1)
        largest = bool(attrs.get("largest", 1))
        vals, idxs = torch.topk(ins[0], k, dim=axis, largest=largest, sorted=True)
        return [vals, idxs]
    if op == "OneHot":
        indices, vals = ins[0].long(), ins[2]
        depth = static_meta["depth"] if static_meta is not None else int(ins[1].item())
        axis = attrs.get("axis", -1)
        indices = torch.where(indices < 0, indices + depth, indices)
        oh = F.one_hot(indices, num_classes=depth)
        out = torch.where(oh.bool(), vals[1], vals[0])
        if axis != -1 and axis != out.ndim - 1:
            if axis < 0:
                axis += out.ndim
            perm = list(range(out.ndim - 1))
            perm.insert(axis, out.ndim - 1)
            out = out.permute(*perm)
        return [out]
    if op == "CumSum":
        axis = static_meta["axis"] if static_meta is not None else int(ins[1].item())
        return [torch.cumsum(ins[0], dim=axis)]
    if op == "Einsum":
        return [torch.einsum(attrs["equation"], *ins)]
    if op == "Pad":
        pads = static_meta["pads"] if static_meta is not None else _to_int_list(ins[1])
        val = static_meta["val"] if static_meta is not None else (float(ins[2].item()) if len(ins) > 2 and ins[2] is not None else 0.0)
        return [_onnx_pad_constant(ins[0], pads, val)]
    if op == "Resize":
        x = ins[0]
        if static_meta is not None:
            scale = static_meta.get("scale")
            size = static_meta.get("size")
        else:
            scales = ins[2] if len(ins) > 2 and ins[2] is not None and ins[2].numel() > 0 else None
            sizes = ins[3] if len(ins) > 3 and ins[3] is not None and ins[3].numel() > 0 else None
            scale = [float(s) for s in scales.tolist()[2:]] if scales is not None else None
            size = [int(s) for s in sizes.tolist()[2:]] if sizes is not None else None
        mode = attrs.get("mode", "nearest")
        if size is not None:
            return [F.interpolate(x, size=size, mode=mode)]
        return [F.interpolate(x, scale_factor=scale, mode=mode)]
    if op == "Shape":
        return [torch.tensor(list(ins[0].shape), dtype=torch.int64, device=ins[0].device)]
    if op == "ConstantOfShape":
        shape = static_meta["shape"] if static_meta is not None else _to_int_list(ins[0])
        v_arr = attrs.get("value", np.array([0.0], np.float32))
        val = v_arr.reshape(-1)[0].item()
        dt = torch.from_numpy(v_arr).dtype
        dev = static_meta["device"] if static_meta is not None else ins[0].device
        return [torch.full(shape, val, dtype=dt, device=dev)]
    if op == "Range":
        if static_meta is not None:
            return [static_meta["tensor"]]
        s, e, st = ins[0].item(), ins[1].item(), ins[2].item()
        return [torch.arange(s, e, st, dtype=ins[0].dtype, device=ins[0].device)]
    raise NotImplementedError(f"Unsupported ONNX op: {op}")


class SonicPlannerGPU:
    """Constant-folded, vmap-batched GPU PyTorch runner for planner_sonic.onnx.

    At load time:
      1. Parses planner_sonic.onnx protobuf and places all weights on GPU.
      2. Runs a constant-folding + static-shape-capture pass at B=1, collapsing
         all ~3,000 constant/shape subgraphs into static Python metadata.
      3. Wraps the single-sample forward in `torch.func.vmap` so ANY batch size B
         runs as native batched GPU cuBLAS / cuDNN kernels with mathematical
         equivalence to B=1 (zero manual batch-dim patching required!).
    """

    def __init__(self, onnx_path: str, device: torch.device,
                 heavy_dtype: torch.dtype | None = torch.float16,
                 graph_chunks: tuple[int, ...] = (256, 1024),
                 compiled_chunks: tuple[int, ...] = ()):
        self.device = device
        self.heavy_dtype = heavy_dtype
        inputs, outputs, inits, nodes = parse_onnx_graph(onnx_path)
        self.input_names = inputs
        self.output_names = outputs

        # Build initial constant map on device (fp32/int64/bool)
        const_vals: dict[str, torch.Tensor] = {}
        for k, arr in inits.items():
            const_vals[k] = torch.from_numpy(arr).to(device)
        for op, name, ins, outs, attrs in nodes:
            if op == "Constant":
                const_vals[outs[0]] = torch.from_numpy(attrs["value"]).to(device)

        # Trace once with a sample B=1 input to fold all pure-constant/shape subgraphs
        # AND capture static integer metadata for Reshape/Slice/Expand/etc.
        ctx0 = torch.zeros((1, 4, 36), dtype=torch.float32, device=device)
        ctx0[:, :, 2] = S.INIT_ROOT_Z
        ctx0[:, :, 3] = 1.0
        sample_in = {
            "context_mujoco_qpos": ctx0,
            "target_vel": torch.tensor([-1.0], dtype=torch.float32, device=device),
            "mode": torch.tensor([0], dtype=torch.int64, device=device),
            "movement_direction": torch.zeros((1, 3), dtype=torch.float32, device=device),
            "facing_direction": torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device),
            "random_seed": torch.tensor([S.SEED], dtype=torch.int64, device=device),
            "has_specific_target": torch.zeros((1, 1), dtype=torch.int64, device=device),
            "specific_target_positions": torch.zeros((1, 4, 3), dtype=torch.float32, device=device),
            "specific_target_headings": torch.zeros((1, 4), dtype=torch.float32, device=device),
            "allowed_pred_num_tokens": torch.from_numpy(S.ALLOWED_TOKENS.copy()).to(device),
            "height": torch.tensor([-1.0], dtype=torch.float32, device=device),
        }
        # Only these 4 inputs vary across our collection calls (others are constant!)
        # Keep all 11 dynamic? Actually in SONIC deploy: random_seed, has_specific_target,
        # specific_target_positions, specific_target_headings, allowed_pred_num_tokens are
        # ALWAYS constant (SEED=1234, zeros, ALLOWED_TOKENS), while ctx, target_vel, mode,
        # movement_direction, facing_direction, height can vary!
        self.var_inputs = (
            "context_mujoco_qpos",
            "target_vel",
            "mode",
            "movement_direction",
            "facing_direction",
            "height",
        )
        # Fold fixed inputs into const_vals!
        for k, v in sample_in.items():
            if k not in self.var_inputs:
                const_vals[k] = v

        env: dict[str, torch.Tensor] = dict(const_vals)
        is_const: set[str] = set(const_vals.keys())
        for k in self.var_inputs:
            env[k] = sample_in[k]

        live_ops = []
        with torch.no_grad():
            for op, name, ins, outs, attrs in nodes:
                if op == "Constant":
                    continue
                in_tensors = [env[i] if i else None for i in ins]
                all_c = all((not i) or (i in is_const) for i in ins)
                # Shape op is always static for static-shape graph!
                if op == "Shape":
                    all_c = True
                res = _eval_op(op, in_tensors, attrs, static_meta=None, heavy_dtype=None)
                for o, r in zip(outs, res):
                    if o:
                        env[o] = r
                if all_c:
                    for o, r in zip(outs, res):
                        if o:
                            const_vals[o] = r
                            is_const.add(o)
                    continue

                # Capture static metadata for shape/index args that are constant
                meta: dict[str, Any] | None = None
                if op == "Reshape":
                    assert ins[1] in is_const, f"Dynamic Reshape {name}"
                    meta = {"shape": _to_int_list(in_tensors[1])}
                elif op == "Unsqueeze":
                    assert ins[1] in is_const, f"Dynamic Unsqueeze {name}"
                    meta = {"axes": _to_int_list(in_tensors[1])}
                elif op == "Squeeze":
                    axes = None
                    if len(ins) > 1 and ins[1]:
                        assert ins[1] in is_const, f"Dynamic Squeeze {name}"
                        axes = _to_int_list(in_tensors[1])
                    meta = {"axes": axes}
                elif op == "Expand":
                    assert ins[1] in is_const, f"Dynamic Expand {name}"
                    meta = {"shape": _to_int_list(in_tensors[1])}
                elif op == "Tile":
                    assert ins[1] in is_const, f"Dynamic Tile {name}"
                    meta = {"reps": _to_int_list(in_tensors[1])}
                elif op == "Slice":
                    assert all((not i) or (i in is_const) for i in ins[1:]), f"Dynamic Slice {name}"
                    x = in_tensors[0]
                    starts = _to_int_list(in_tensors[1])
                    ends = _to_int_list(in_tensors[2])
                    axes = _to_int_list(in_tensors[3]) if len(ins) > 3 and ins[3] else list(range(len(starts)))
                    steps = _to_int_list(in_tensors[4]) if len(ins) > 4 and ins[4] else [1] * len(starts)
                    sl = [slice(None)] * x.ndim
                    for s, e, a, st in zip(starts, ends, axes, steps):
                        a = a + x.ndim if a < 0 else a
                        n = x.shape[a]
                        if st > 0:
                            s = max(0, s + n if s < 0 else s)
                            e = min(n, e + n if e < 0 else e)
                        else:
                            s = min(n - 1, s + n if s < 0 else s)
                            e = None if e < -n else (e + n if e < 0 else e)
                        sl[a] = slice(s, e, st)
                    neg_idx = {
                        a: torch.tensor(list(range(x.shape[a]))[s_a], dtype=torch.long, device=device)
                        for a, s_a in enumerate(sl)
                        if s_a.step is not None and s_a.step < 0
                    }
                    meta = {"slices": tuple(sl), "neg_idx": neg_idx}
                elif op == "Split":
                    if len(ins) > 1 and ins[1]:
                        assert ins[1] in is_const, f"Dynamic Split {name}"
                        meta = {"sizes": _to_int_list(in_tensors[1])}
                    else:
                        n_out = len(outs)
                        ax = attrs.get("axis", 0)
                        dim_n = in_tensors[0].shape[ax]
                        base, rem = divmod(dim_n, n_out)
                        meta = {"sizes": [base + (1 if j < rem else 0) for j in range(n_out)]}
                elif op == "ReduceSum":
                    axes = None
                    if len(ins) > 1 and ins[1]:
                        assert ins[1] in is_const, f"Dynamic ReduceSum {name}"
                        axes = _to_int_list(in_tensors[1])
                    meta = {"axes": axes}
                elif op == "TopK":
                    assert ins[1] in is_const, f"Dynamic TopK {name}"
                    meta = {"k": int(in_tensors[1].item())}
                elif op == "OneHot":
                    assert ins[1] in is_const, f"Dynamic OneHot {name}"
                    meta = {"depth": int(in_tensors[1].item())}
                elif op == "CumSum":
                    assert ins[1] in is_const, f"Dynamic CumSum {name}"
                    meta = {"axis": int(in_tensors[1].item())}
                elif op == "Pad":
                    assert all((not i) or (i in is_const) for i in ins[1:]), f"Dynamic Pad {name}"
                    val = float(in_tensors[2].item()) if len(ins) > 2 and in_tensors[2] is not None else 0.0
                    meta = {"pads": _to_int_list(in_tensors[1]), "val": val}
                elif op == "Resize":
                    scales = in_tensors[2] if len(ins) > 2 and in_tensors[2] is not None and in_tensors[2].numel() > 0 else None
                    sizes = in_tensors[3] if len(ins) > 3 and in_tensors[3] is not None and in_tensors[3].numel() > 0 else None
                    meta = {
                        "scale": [float(s) for s in scales.tolist()[2:]] if scales is not None else None,
                        "size": [int(s) for s in sizes.tolist()[2:]] if sizes is not None else None,
                    }
                elif op == "ConstantOfShape":
                    assert ins[0] in is_const, f"Dynamic ConstantOfShape {name}"
                    meta = {"shape": _to_int_list(in_tensors[0]), "device": device}
                elif op == "Range":
                    assert all(i in is_const for i in ins), f"Dynamic Range {name}"
                    meta = {"tensor": res[0]}
                live_ops.append((op, ins, outs, attrs, meta))

        # Prune dead ops & build fast slot-indexed execution schedule with refcount freeing!
        needed = set(self.output_names)
        kept = []
        for entry in reversed(live_ops):
            op, ins, outs, attrs, meta = entry
            if any(o in needed for o in outs if o):
                kept.append(entry)
                for i in ins:
                    if i:
                        needed.add(i)
        kept.reverse()

        # Assign integer tensor slots & pre-cast weights that are ONLY used by MatMul/Gemm/Conv
        self.consts: dict[str, torch.Tensor] = {k: const_vals[k] for k in needed if k in const_vals}
        if heavy_dtype is not None:
            heavy_users: dict[str, set[str]] = {}
            for op, ins, outs, attrs, meta in kept:
                for idx_i, i in enumerate(ins):
                    if i and i in self.consts:
                        # For Gemm, ins[2] is bias (kept fp32); for Conv, ins[1] is w and ins[2] is bias
                        is_heavy_arg = (op == "MatMul") or (op == "Gemm" and idx_i < 2) or (op == "Conv" and idx_i >= 1)
                        heavy_users.setdefault(i, set()).add("heavy" if is_heavy_arg else "other")
            for k, uses in heavy_users.items():
                if uses == {"heavy"} and self.consts[k].is_floating_point():
                    self.consts[k] = self.consts[k].to(heavy_dtype).contiguous()
        self.n_live_ops = len(kept)

        # Compute last-use index for each non-const tensor to free intermediate memory eagerly
        last_use: dict[str, int] = {}
        for step_idx, (op, ins, outs, attrs, meta) in enumerate(kept):
            for i in ins:
                if i and i not in self.consts:
                    last_use[i] = step_idx
        for o in self.output_names:
            last_use[o] = len(kept)

        # Map tensor names -> slot indices
        name_to_slot: dict[str, int] = {}
        for k in self.var_inputs:
            name_to_slot[k] = len(name_to_slot)
        for k in self.consts:
            if k not in name_to_slot:
                name_to_slot[k] = len(name_to_slot)
        for op, ins, outs, attrs, meta in kept:
            for o in outs:
                if o and o not in name_to_slot:
                    name_to_slot[o] = len(name_to_slot)
        self.n_slots = len(name_to_slot)
        self.out_slots = tuple(name_to_slot[o] for o in self.output_names)
        self.const_slots = [(name_to_slot[k], v) for k, v in self.consts.items()]

        # Precompile schedule with integer slots & free-lists
        sched = []
        for step_idx, (op, ins, outs, attrs, meta) in enumerate(kept):
            in_sl = tuple(name_to_slot[i] if i else -1 for i in ins)
            out_sl = tuple(name_to_slot[o] if o else -1 for o in outs)
            to_free = tuple(
                name_to_slot[i] for i in set(ins)
                if i and i not in self.consts and last_use.get(i, -1) == step_idx
            )
            sched.append((op, in_sl, out_sl, attrs, meta, to_free))
        self.sched = sched

        # Build vmap-batched forward
        def _single_fwd(ctx, target_vel, mode, move_dir, face_dir, height):
            slots: list[torch.Tensor | None] = [None] * self.n_slots
            slots[0] = ctx
            slots[1] = target_vel
            slots[2] = mode
            slots[3] = move_dir
            slots[4] = face_dir
            slots[5] = height
            for idx, val in self.const_slots:
                slots[idx] = val
            hdt = self.heavy_dtype
            for op, in_sl, out_sl, attrs, meta, to_free in self.sched:
                in_t = [slots[i] if i >= 0 else None for i in in_sl]
                res = _eval_op(op, in_t, attrs, static_meta=meta, heavy_dtype=hdt)
                for o_idx, r in zip(out_sl, res):
                    if o_idx >= 0:
                        slots[o_idx] = r
                for f_idx in to_free:
                    slots[f_idx] = None
            return slots[self.out_slots[0]], slots[self.out_slots[1]]

        self._single_fwd = _single_fwd
        self._vmap_fwd = torch.func.vmap(_single_fwd, in_dims=(0, 0, 0, 0, 0, 0))

        # Capture CUDA Graphs or Inductor-compiled graphs for fixed chunk sizes
        self._graphs: dict[int, tuple] = {}
        self._compiled: dict[int, tuple] = {}
        for cs in sorted(compiled_chunks):
            self._compile_chunk(cs)
        for cs in sorted(graph_chunks):
            if cs not in self._compiled:
                self._capture_graph(cs)

    def _compile_chunk(self, cs: int) -> None:
        from torch.fx.experimental.proxy_tensor import make_fx

        dev = self.device
        b_ctx = torch.zeros((cs, 1, 4, 36), dtype=torch.float32, device=dev)
        b_ctx[:, :, :, 2] = S.INIT_ROOT_Z
        b_ctx[:, :, :, 3] = 1.0
        b_vel = torch.full((cs, 1), -1.0, dtype=torch.float32, device=dev)
        b_mod = torch.zeros((cs, 1), dtype=torch.int64, device=dev)
        b_md = torch.zeros((cs, 1, 3), dtype=torch.float32, device=dev)
        b_fd = torch.zeros((cs, 1, 3), dtype=torch.float32, device=dev)
        b_fd[:, :, 0] = 1.0
        b_h = torch.full((cs, 1), -1.0, dtype=torch.float32, device=dev)
        with torch.no_grad():
            gm = make_fx(self._vmap_fwd)(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
            cgm = torch.compile(gm, mode="reduce-overhead")
            # Trigger compilation + CUDA graph capture inside Inductor
            cgm(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
            cgm(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
        torch.cuda.synchronize(device=dev)
        self._compiled[cs] = (cgm, (b_ctx, b_vel, b_mod, b_md, b_fd, b_h))

    def _capture_graph(self, cs: int) -> None:
        dev = self.device
        b_ctx = torch.zeros((cs, 1, 4, 36), dtype=torch.float32, device=dev)
        b_ctx[:, :, :, 2] = S.INIT_ROOT_Z
        b_ctx[:, :, :, 3] = 1.0
        b_vel = torch.full((cs, 1), -1.0, dtype=torch.float32, device=dev)
        b_mod = torch.zeros((cs, 1), dtype=torch.int64, device=dev)
        b_md = torch.zeros((cs, 1, 3), dtype=torch.float32, device=dev)
        b_fd = torch.zeros((cs, 1, 3), dtype=torch.float32, device=dev)
        b_fd[:, :, 0] = 1.0
        b_h = torch.full((cs, 1), -1.0, dtype=torch.float32, device=dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                o_q, o_n = self._vmap_fwd(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
        torch.cuda.current_stream(device=dev).wait_stream(s)
        torch.cuda.synchronize(device=dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), torch.no_grad():
            o_q, o_n = self._vmap_fwd(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
        torch.cuda.synchronize(device=dev)
        self._graphs[cs] = (g, (b_ctx, b_vel, b_mod, b_md, b_fd, b_h), (o_q, o_n))

    @torch.no_grad()
    def forward_batch(
        self,
        ctx: torch.Tensor,         # [B, 4, 36] fp32
        target_vel: torch.Tensor,  # [B] fp32
        mode: torch.Tensor,        # [B] int64
        move_dir: torch.Tensor,    # [B, 3] fp32
        face_dir: torch.Tensor,    # [B, 3] fp32
        height: torch.Tensor,      # [B] fp32
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batched kPlanner -> (qpos_30hz [B, 64, 36], num_pred_frames [B])."""
        B = ctx.shape[0]
        if B == 0:
            return (
                torch.empty((0, 64, 36), dtype=torch.float32, device=self.device),
                torch.empty((0,), dtype=torch.int32, device=self.device),
            )
        if not self._graphs and not self._compiled:
            cs = chunk_size or 1024
            out_q = torch.empty((B, 64, 36), dtype=torch.float32, device=self.device)
            out_n = torch.empty((B,), dtype=torch.int32, device=self.device)
            for s in range(0, B, cs):
                e = min(s + cs, B)
                qpos, nfrm = self._vmap_fwd(
                    ctx[s:e].unsqueeze(1), target_vel[s:e].unsqueeze(1), mode[s:e].unsqueeze(1),
                    move_dir[s:e].unsqueeze(1), face_dir[s:e].unsqueeze(1), height[s:e].unsqueeze(1),
                )
                out_q[s:e] = qpos.squeeze(1)
                out_n[s:e] = nfrm.squeeze(1)
            return out_q, out_n

        # Prefer compiled/graphed buckets covering rem cleanly
        sizes = sorted(set(self._graphs.keys()) | set(self._compiled.keys()))
        max_cs = sizes[-1]
        out_q = torch.empty((B, 64, 36), dtype=torch.float32, device=self.device)
        out_n = torch.empty((B,), dtype=torch.int32, device=self.device)
        s = 0
        while s < B:
            rem = B - s
            cs = max_cs
            for cand in sizes:
                if cand >= rem:
                    cs = cand
                    break
            n = min(rem, cs)
            if cs in self._compiled:
                cgm, bufs = self._compiled[cs]
                b_ctx, b_vel, b_mod, b_md, b_fd, b_h = bufs
                b_ctx[:n, 0].copy_(ctx[s : s + n])
                b_vel[:n, 0].copy_(target_vel[s : s + n])
                b_mod[:n, 0].copy_(mode[s : s + n])
                b_md[:n, 0].copy_(move_dir[s : s + n])
                b_fd[:n, 0].copy_(face_dir[s : s + n])
                b_h[:n, 0].copy_(height[s : s + n])
                if n < cs:
                    b_ctx[n:, 0].copy_(ctx[s : s + 1].expand(cs - n, -1, -1))
                    b_vel[n:, 0].fill_(-1.0)
                    b_mod[n:, 0].zero_()
                    b_md[n:, 0].zero_()
                    b_fd[n:, 0].copy_(face_dir[s : s + 1].expand(cs - n, -1))
                    b_h[n:, 0].fill_(-1.0)
                oq, on = cgm(b_ctx, b_vel, b_mod, b_md, b_fd, b_h)
                out_q[s : s + n].copy_(oq[:n, 0])
                out_n[s : s + n].copy_(on[:n, 0])
            else:
                g, bufs, outs = self._graphs[cs]
                b_ctx, b_vel, b_mod, b_md, b_fd, b_h = bufs
                b_ctx[:n, 0].copy_(ctx[s : s + n])
                b_vel[:n, 0].copy_(target_vel[s : s + n])
                b_mod[:n, 0].copy_(mode[s : s + n])
                b_md[:n, 0].copy_(move_dir[s : s + n])
                b_fd[:n, 0].copy_(face_dir[s : s + n])
                b_h[:n, 0].copy_(height[s : s + n])
                if n < cs:
                    b_ctx[n:, 0].copy_(ctx[s : s + 1].expand(cs - n, -1, -1))
                    b_vel[n:, 0].fill_(-1.0)
                    b_mod[n:, 0].zero_()
                    b_md[n:, 0].zero_()
                    b_fd[n:, 0].copy_(face_dir[s : s + 1].expand(cs - n, -1))
                    b_h[n:, 0].fill_(-1.0)
                g.replay()
                out_q[s : s + n].copy_(outs[0][:n, 0])
                out_n[s : s + n].copy_(outs[1][:n, 0])
            s += n
        return out_q, out_n


# ======================================================================================
# 3. Vectorized GPU Quaternion & Motion Math + BatchedSonicPolicy
# ======================================================================================
T_MOT_MAX = 80


def qconj_t(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def qmul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def qrot_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u = q[..., 1:4]
    w = q[..., 0:1]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def qrot_inv_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return qrot_t(qconj_t(q), v)


def heading_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    half = 0.5 * torch.atan2(r10, r00)
    z0 = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z0, z0, torch.sin(half)], dim=-1)


def rot6_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    return torch.stack([r00, r01, r10, r11, r20, r21], dim=-1)


def gravity_t(q: torch.Tensor) -> torch.Tensor:
    """rotate(conj(q), (0, 0, -1)) = -[R20, R21, R22]."""
    w, x, y, z = q.unbind(-1)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([-r20, -r21, -r22], dim=-1)


def slerp_t(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Shortest-arc slerp matching runtime.py:slerp. t broadcasts to q0[..., :1]."""
    d = (q0 * q1).sum(dim=-1, keepdim=True)
    neg = d < 0.0
    q1 = torch.where(neg, -q1, q1)
    d = torch.where(neg, -d, d)
    t_b = t.unsqueeze(-1) if t.ndim < q0.ndim else t
    # Linear path when nearly parallel
    q_lin = q0 + t_b * (q1 - q0)
    q_lin = q_lin / torch.linalg.vector_norm(q_lin, dim=-1, keepdim=True).clamp(min=1e-9)
    # Spherical path
    d_clamped = d.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    th = torch.acos(d_clamped)
    s = torch.sin(th).clamp(min=1e-9)
    q_sph = (torch.sin((1.0 - t_b) * th) * q0 + torch.sin(t_b * th) * q1) / s
    return torch.where(d > 0.9995, q_lin, q_sph)


def facing_from_quat_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (x * y + z * w), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], dim=-1)


class SonicSimMeta:
    """Adapter presenting SONIC's PD metadata & joint order to `gpu_env.BatchedWarpSim`."""

    def __init__(self, scalebfm_meta: dict, cfg):
        self.meta = S.sonic_meta(scalebfm_meta)
        self.cfg = cfg
        self.jn = list(self.meta["joint_names"])


class BatchedSonicPolicy:
    """Exact vectorized GPU implementation of SonicPolicy + SonicMotor (teleop vr3pt, in-place)."""

    def __init__(
        self,
        B: int,
        joint_names: list[str],
        encdec: SonicEncDecGPU,
        planner: SonicPlannerGPU,
        vr_fk,  # WarpG1FK selecting ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link") in sim order
        device: torch.device,
    ):
        self.B = B
        self.dev = device
        self.encdec = encdec
        self.planner = planner
        self.vr_fk = vr_fk
        self.jn = list(joint_names)

        from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES
        self.to_mj = torch.tensor([self.jn.index(n) for n in MUJOCO_JOINT_NAMES], dtype=torch.long, device=device)
        self.from_mj = torch.tensor([MUJOCO_JOINT_NAMES.index(n) for n in self.jn], dtype=torch.long, device=device)
        self.mj2il = torch.tensor(MUJOCO_TO_ISAACLAB, dtype=torch.long, device=device)
        self.il2mj = torch.tensor(ISAACLAB_TO_MUJOCO, dtype=torch.long, device=device)
        self.def_ang_mj = torch.tensor(DEFAULT_ANGLES, dtype=torch.float32, device=device)
        self.act_scale_mj = torch.tensor(ACTION_SCALE, dtype=torch.float32, device=device)
        self.vr_offsets = torch.tensor(np.stack(S.VR_OFFSETS, axis=0), dtype=torch.float32, device=device)  # (3, 3)

        # Precomputed constants for resampling / future indexing
        self._f80 = torch.arange(T_MOT_MAX, dtype=torch.float32, device=device)[None, :]
        self._f80_long = torch.arange(T_MOT_MAX, dtype=torch.long, device=device)[None, :]
        self._fut_off = torch.arange(S.FUTURE, dtype=torch.long, device=device)[None, :] * S.FUTURE_STEP  # (1, 10)
        self._ctx_dt = torch.arange(4, dtype=torch.float32, device=device)[None, :] / S.PLANNER_FPS  # (1, 4)

        # Per-env policy state
        self.hist_av = torch.zeros((B, S.HISTORY, 3), dtype=torch.float32, device=device)
        self.hist_q = torch.zeros((B, S.HISTORY, 29), dtype=torch.float32, device=device)
        self.hist_dq = torch.zeros((B, S.HISTORY, 29), dtype=torch.float32, device=device)
        self.hist_act = torch.zeros((B, S.HISTORY, 29), dtype=torch.float32, device=device)
        self.hist_grav = torch.zeros((B, S.HISTORY, 3), dtype=torch.float32, device=device)
        self.hist_grav[:, :, 2] = 1.0  # zero-quat gravity = (0, 0, +1)

        self.last_action = torch.zeros((B, 29), dtype=torch.float32, device=device)
        self.pol_k = torch.zeros((B,), dtype=torch.long, device=device)

        # Playing motion buffers [B, T_MOT_MAX, ...]
        self.mot_pos = torch.zeros((B, T_MOT_MAX, 3), dtype=torch.float32, device=device)
        self.mot_quat = torch.zeros((B, T_MOT_MAX, 4), dtype=torch.float32, device=device)
        self.mot_quat[:, :, 0] = 1.0
        self.mot_q = torch.zeros((B, T_MOT_MAX, 29), dtype=torch.float32, device=device)
        self.mot_dq = torch.zeros((B, T_MOT_MAX, 29), dtype=torch.float32, device=device)
        self.mot_T = torch.ones((B,), dtype=torch.long, device=device)
        self.mot_frame = torch.zeros((B,), dtype=torch.long, device=device)

        # Pending motion buffers (for 1-tick latency crossfade merge)
        self.pend_pos = torch.zeros((B, T_MOT_MAX, 3), dtype=torch.float32, device=device)
        self.pend_quat = torch.zeros((B, T_MOT_MAX, 4), dtype=torch.float32, device=device)
        self.pend_quat[:, :, 0] = 1.0
        self.pend_q = torch.zeros((B, T_MOT_MAX, 29), dtype=torch.float32, device=device)
        self.pend_dq = torch.zeros((B, T_MOT_MAX, 29), dtype=torch.float32, device=device)
        self.pend_T = torch.ones((B,), dtype=torch.long, device=device)
        self.pend_fgen = torch.zeros((B,), dtype=torch.long, device=device)
        self.pend_merge_k = torch.zeros((B,), dtype=torch.long, device=device)
        self.pend_valid = torch.zeros((B,), dtype=torch.bool, device=device)

        # Heading anchor
        self.init_base = torch.zeros((B, 4), dtype=torch.float32, device=device)
        self.init_base[:, 0] = 1.0
        self.init_ref = torch.zeros((B, 4), dtype=torch.float32, device=device)
        self.init_ref[:, 0] = 1.0
        self.apply = torch.zeros((B, 4), dtype=torch.float32, device=device)
        self.apply[:, 0] = 1.0

        # Last movement state (for exact replan check)
        self.last_mode = torch.zeros((B,), dtype=torch.long, device=device)
        self.last_height = torch.full((B,), -1.0, dtype=torch.float32, device=device)
        self.last_facing = torch.zeros((B, 3), dtype=torch.float32, device=device)
        self.last_facing[:, 0] = 1.0
        self.squatting = torch.zeros((B,), dtype=torch.bool, device=device)

        # Idle leg re-adaptation state (0=idle, 1=adapting, 2=recovering)
        self.readapt_stored = torch.zeros((B,), dtype=torch.bool, device=device)
        self.readapt_state = torch.zeros((B,), dtype=torch.long, device=device)
        self.readapt_orig = torch.zeros((B, 12), dtype=torch.float32, device=device)

        # Profiling counters (CUDA events drained periodically for exact zero-stall GPU timing)
        self.n_planner_calls = 0
        self.t_planner = 0.0
        self.t_encdec = 0.0
        self.t_fk = 0.0
        self._ev_plan: list[tuple] = []
        self._ev_encdec: list[tuple] = []
        self._ev_fk: list[tuple] = []

    def drain_gpu_timers(self) -> None:
        """Sum completed CUDA events into t_planner / t_encdec / t_fk (call after a GPU sync)."""
        for ev_s, ev_e in self._ev_plan:
            self.t_planner += ev_s.elapsed_time(ev_e) * 1e-3
        for ev_s, ev_e in self._ev_encdec:
            self.t_encdec += ev_s.elapsed_time(ev_e) * 1e-3
        for ev_s, ev_e in self._ev_fk:
            self.t_fk += ev_s.elapsed_time(ev_e) * 1e-3
        self._ev_plan.clear()
        self._ev_encdec.clear()
        self._ev_fk.clear()

    def clear_gpu_timers(self) -> None:
        self.n_planner_calls = 0
        self.t_planner = 0.0
        self.t_encdec = 0.0
        self.t_fk = 0.0
        self._ev_plan.clear()
        self._ev_encdec.clear()
        self._ev_fk.clear()

    def _from_planner_t(
        self, qpos30: torch.Tensor, n30: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized runtime.py:from_planner (30 Hz -> 50 Hz, padded to T_MOT_MAX=80)."""
        K = qpos30.shape[0]
        n30_l = n30.long().clamp(min=1, max=64)
        n50 = torch.floor(n30_l.float() / S.PLANNER_FPS * 50.0).long().clamp(min=1, max=T_MOT_MAX)
        f30 = self._f80 * (S.PLANNER_FPS / 50.0)  # (1, 80)
        max30 = (n30_l - 1).unsqueeze(1)          # (K, 1)
        f0 = torch.floor(f30).long().clamp(max=max30)   # (K, 80)
        f1 = (f0 + 1).clamp(max=max30)                  # (K, 80)
        w = (f30 - f0.float()).clamp(0.0, 1.0)          # (K, 80)
        w0 = (1.0 - w).unsqueeze(-1)
        w1 = w.unsqueeze(-1)

        k_idx = torch.arange(K, device=self.dev).unsqueeze(1)
        q0 = qpos30[k_idx, f0]  # (K, 80, 36)
        q1 = qpos30[k_idx, f1]  # (K, 80, 36)
        pos = w0 * q0[:, :, :3] + w1 * q1[:, :, :3]
        quat = slerp_t(q0[:, :, 3:7], q1[:, :, 3:7], w)
        q = w0 * q0[:, :, 7:] + w1 * q1[:, :, 7:]

        dq = torch.zeros_like(q)
        dq[:, :-1] = (q[:, 1:] - q[:, :-1]) * 50.0
        has_gt1 = n50 > 1
        if has_gt1.any():
            hi = has_gt1.nonzero(as_tuple=False).squeeze(-1)
            last_i = n50[hi] - 1
            dq[hi, last_i] = dq[hi, last_i - 1]
        return pos, quat, q, dq, n50

    def _sample_ctx(self, ids: torch.Tensor, fgen: torch.Tensor) -> torch.Tensor:
        """Sample 4 context frames at 30 Hz starting at fgen*DT from playing motion."""
        K = ids.shape[0]
        t = fgen.float().unsqueeze(1) * S.DT + self._ctx_dt  # (K, 4)
        f = t / S.DT
        max_f = (self.mot_T[ids] - 1).unsqueeze(1)
        f0 = torch.floor(f).long().clamp(max=max_f)
        f1 = (f0 + 1).clamp(max=max_f)
        w = torch.where(f1 > f0, f - f0.float(), torch.zeros_like(f))
        w0 = (1.0 - w).unsqueeze(-1)
        w1 = w.unsqueeze(-1)

        ids_2 = ids.unsqueeze(1)
        pos = w0 * self.mot_pos[ids_2, f0] + w1 * self.mot_pos[ids_2, f1]
        quat = slerp_t(self.mot_quat[ids_2, f0], self.mot_quat[ids_2, f1], w)
        q = w0 * self.mot_q[ids_2, f0] + w1 * self.mot_q[ids_2, f1]
        return torch.cat([pos, quat, q], dim=-1)  # (K, 4, 36)

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor, q_s: torch.Tensor, root_quat: torch.Tensor) -> None:
        """Exact batched SonicPolicy.reset for a subset of env_ids (K,)."""
        import time

        K = int(env_ids.numel())
        if K == 0:
            return
        self.hist_av[env_ids] = 0.0
        self.hist_q[env_ids] = 0.0
        self.hist_dq[env_ids] = 0.0
        self.hist_act[env_ids] = 0.0
        self.hist_grav[env_ids] = 0.0
        self.hist_grav[env_ids, :, 2] = 1.0
        self.last_action[env_ids] = 0.0
        self.pol_k[env_ids] = 0
        self.pend_valid[env_ids] = False
        self.readapt_stored[env_ids] = False
        self.readapt_state[env_ids] = 0
        self.squatting[env_ids] = False

        q_mj = q_s[:, self.to_mj]  # (K, 29)
        ctx = torch.zeros((K, 4, 36), dtype=torch.float32, device=self.dev)
        ctx[:, :, 2] = S.INIT_ROOT_Z
        ctx[:, :, 3] = 1.0
        ctx[:, :, 7:] = q_mj.unsqueeze(1)
        tvel = torch.full((K,), -1.0, dtype=torch.float32, device=self.dev)
        mode = torch.zeros((K,), dtype=torch.int64, device=self.dev)
        mdir = torch.zeros((K, 3), dtype=torch.float32, device=self.dev)
        fdir = torch.zeros((K, 3), dtype=torch.float32, device=self.dev)
        fdir[:, 0] = 1.0
        h = torch.full((K,), -1.0, dtype=torch.float32, device=self.dev)

        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        qpos30, n30 = self.planner.forward_batch(ctx, tvel, mode, mdir, fdir, h)
        e1.record()
        self._ev_plan.append((e0, e1))
        self.n_planner_calls += K

        pos, quat, q, dq, n50 = self._from_planner_t(qpos30, n30)
        self.mot_pos[env_ids] = pos
        self.mot_quat[env_ids] = quat
        self.mot_q[env_ids] = q
        self.mot_dq[env_ids] = dq
        self.mot_T[env_ids] = n50
        self.mot_frame[env_ids] = 0

        self.init_base[env_ids] = root_quat
        self.init_ref[env_ids] = quat[:, 0]
        app = qmul_t(heading_t(root_quat), qconj_t(heading_t(quat[:, 0])))
        self.apply[env_ids] = app
        self.last_mode[env_ids] = S.IDLE
        self.last_height[env_ids] = -1.0
        self.last_facing[env_ids] = qrot_t(app, fdir)

    @torch.no_grad()
    def step(
        self,
        active_mask: torch.Tensor,     # (B,) bool
        q_s: torch.Tensor,             # (B, 29) sim/ScaleBFM order
        dq_s: torch.Tensor,            # (B, 29) sim/ScaleBFM order
        root_quat: torch.Tensor,       # (B, 4) wxyz
        ang_vel: torch.Tensor,         # (B, 3)
        ref_pos: torch.Tensor,         # (B, 3) free-joint ref pos (for episode envs)
        ref_quat: torch.Tensor,        # (B, 4) free-joint ref quat
        ref_q_mj: torch.Tensor,        # (B, 29) ref joints in MuJoCo order
        root_est: torch.Tensor,        # (B, 3) OdoRoot pelvis estimate
        in_settle_mask: torch.Tensor,  # (B,) bool: True during 2s reset settle
    ) -> torch.Tensor:
        """One 50 Hz SONIC tick for all B worlds -> target joint positions (B, 29, sim order)."""
        import time

        B = self.B
        b_all = torch.arange(B, device=self.dev)
        q_mj = q_s[:, self.to_mj]
        dq_mj = dq_s[:, self.to_mj]

        # 0. Build command (VR 3-point targets + Movement)
        # During settle: pose is playing plan's own pose, vr_frame is plan's pelvis, mode IDLE, facing = robot yaw
        # During episode: pose is motor ref, vr_frame is (root_est, root_quat), mode IDLE / IDEL_SQUAT, facing = ref yaw
        plan_pos = self.mot_pos[b_all, self.mot_frame]
        plan_quat = self.mot_quat[b_all, self.mot_frame]
        plan_q_mj = self.mot_q[b_all, self.mot_frame]

        fk_pos = torch.where(in_settle_mask.unsqueeze(-1), plan_pos, ref_pos)
        fk_quat = torch.where(in_settle_mask.unsqueeze(-1), plan_quat, ref_quat)
        fk_q_mj = torch.where(in_settle_mask.unsqueeze(-1), plan_q_mj, ref_q_mj)
        ef0 = torch.cuda.Event(enable_timing=True); ef1 = torch.cuda.Event(enable_timing=True)
        ef0.record()
        link_pos, link_quat = self.vr_fk.forward(fk_q_mj, fk_pos, fk_quat)  # (B, 3, 3), (B, 3, 4)
        ef1.record()
        self._ev_fk.append((ef0, ef1))
        self.last_link_pos = link_pos
        self.last_link_quat = link_quat

        vr_pel_pos = torch.where(in_settle_mask.unsqueeze(-1), plan_pos, root_est)
        vr_pel_quat = torch.where(in_settle_mask.unsqueeze(-1), plan_quat, root_quat)
        p_w = link_pos + qrot_t(link_quat, self.vr_offsets.unsqueeze(0).expand(B, 3, 3))
        vr_pos = qrot_inv_t(vr_pel_quat.unsqueeze(1).expand(B, 3, 4), p_w - vr_pel_pos.unsqueeze(1)).reshape(B, 9)
        vr_quat = qmul_t(qconj_t(vr_pel_quat).unsqueeze(1).expand(B, 3, 4), link_quat).reshape(B, 12)

        # Movement (IDLE / IDEL_SQUAT with hysteresis)
        face_ep = facing_from_quat_t(ref_quat)
        face_settle = facing_from_quat_t(root_quat)
        move_facing = torch.where(in_settle_mask.unsqueeze(-1), face_settle, face_ep)

        thresh = torch.where(self.squatting, 0.73, 0.70)
        new_sq = torch.where(in_settle_mask, torch.zeros_like(self.squatting), ref_pos[:, 2] < thresh)
        self.squatting = torch.where(active_mask, new_sq, self.squatting)
        move_mode = torch.where(self.squatting, torch.full_like(self.last_mode, S.IDEL_SQUAT), torch.zeros_like(self.last_mode))
        sq_h = (torch.round(ref_pos[:, 2] / 0.02) * 0.02).clamp(min=0.40)
        move_height = torch.where(self.squatting, sq_h, torch.full_like(sq_h, -1.0))

        # 1. Log to 10-frame history (shift left by 1)
        self.hist_av[:, :-1] = self.hist_av[:, 1:].clone()
        self.hist_av[:, -1] = ang_vel
        self.hist_q[:, :-1] = self.hist_q[:, 1:].clone()
        self.hist_q[:, -1] = (q_mj - self.def_ang_mj)[:, self.mj2il]
        self.hist_dq[:, :-1] = self.hist_dq[:, 1:].clone()
        self.hist_dq[:, -1] = dq_mj[:, self.mj2il]
        self.hist_act[:, :-1] = self.hist_act[:, 1:].clone()
        self.hist_act[:, -1] = self.last_action
        self.hist_grav[:, :-1] = self.hist_grav[:, 1:].clone()
        self.hist_grav[:, -1] = gravity_t(root_quat)

        # 2. Planner tick (every 5th policy tick)
        on_ptick = active_mask & ((self.pol_k % S.PLANNER_EVERY) == 0)
        same = (
            (move_mode == self.last_mode)
            & (move_height == self.last_height)
            & (move_facing == self.last_facing).all(dim=-1)
        )
        need_plan = on_ptick & (~same)
        if need_plan.any():
            ids = need_plan.nonzero(as_tuple=False).squeeze(-1)
            K = int(ids.numel())
            self.last_mode[ids] = move_mode[ids]
            self.last_height[ids] = move_height[ids]
            self.last_facing[ids] = move_facing[ids]
            fgen = self.mot_frame[ids] + S.LOOK_AHEAD
            ctx = self._sample_ctx(ids, fgen)
            fc_p = qrot_inv_t(self.apply[ids], move_facing[ids])
            fc_n = torch.linalg.vector_norm(fc_p, dim=-1, keepdim=True)
            fc_u = torch.where(fc_n > 1e-9, fc_p / fc_n.clamp(min=1e-9), torch.zeros_like(fc_p))
            tvel = torch.full((K,), -1.0, dtype=torch.float32, device=self.dev)
            mdir = torch.zeros((K, 3), dtype=torch.float32, device=self.dev)

            ep0 = torch.cuda.Event(enable_timing=True); ep1 = torch.cuda.Event(enable_timing=True)
            ep0.record()
            qpos30, n30 = self.planner.forward_batch(ctx, tvel, move_mode[ids], mdir, fc_u, move_height[ids])
            ep1.record()
            self._ev_plan.append((ep0, ep1))
            self.n_planner_calls += K

            pos, quat, q, dq, n50 = self._from_planner_t(qpos30, n30)
            self.pend_pos[ids] = pos
            self.pend_quat[ids] = quat
            self.pend_q[ids] = q
            self.pend_dq[ids] = dq
            self.pend_T[ids] = n50
            self.pend_fgen[ids] = fgen
            self.pend_merge_k[ids] = self.pol_k[ids] + 1
            self.pend_valid[ids] = True

        # 3. Heading anchor
        at0 = active_mask & (self.mot_frame == 0)
        if at0.any():
            self.init_ref = torch.where(at0.unsqueeze(-1), self.mot_quat[:, 0], self.init_ref)
        self.apply = qmul_t(heading_t(self.init_base), qconj_t(heading_t(self.init_ref)))

        # 4-5. Teleop Encoder + Decoder
        f_cur = self.mot_frame
        rel = qmul_t(qconj_t(heading_t(root_quat)), qmul_t(self.apply, self.mot_quat[b_all, f_cur]))
        anchor_r6 = rot6_t(rel)  # (B, 6)
        fut_idx = (f_cur.unsqueeze(1) + self._fut_off).clamp(max=(self.mot_T - 1).unsqueeze(1))  # (B, 10)
        b_exp = b_all.unsqueeze(1)
        low_q = self.mot_q[b_exp, fut_idx, :12].reshape(B, 120)
        low_dq = self.mot_dq[b_exp, fut_idx, :12].reshape(B, 120)
        teleop_x = torch.cat([low_q, low_dq, vr_pos, vr_quat, anchor_r6], dim=-1)  # (B, 267)

        proprio = torch.cat([
            self.hist_av.reshape(B, 30),
            self.hist_q.reshape(B, 290),
            self.hist_dq.reshape(B, 290),
            self.hist_act.reshape(B, 290),
            self.hist_grav.reshape(B, 30),
        ], dim=-1)  # (B, 930)

        ed0 = torch.cuda.Event(enable_timing=True); ed1 = torch.cuda.Event(enable_timing=True)
        ed0.record()
        _, action = self.encdec(teleop_x, proprio)
        ed1.record()
        self._ev_encdec.append((ed0, ed1))

        # 6. PD targets
        target_mj = self.def_ang_mj + action[:, self.il2mj] * self.act_scale_mj
        self.last_action = torch.where(active_mask.unsqueeze(-1), action, self.last_action)
        target_s = target_mj[:, self.from_mj]

        # 7. Frame advancement (pending merge + step + IDLE readapt)
        do_merge = active_mask & self.pend_valid & (self.pol_k >= self.pend_merge_k)
        if do_merge.any():
            mids = do_merge.nonzero(as_tuple=False).squeeze(-1)
            self._merge_pending(mids)

        nf = self.mot_frame + 1
        at_end = nf >= self.mot_T
        nf = torch.where(at_end, self.mot_T - 1, nf)
        self.mot_frame = torch.where(active_mask, nf, self.mot_frame)

        do_readapt = active_mask & at_end & (move_mode == S.IDLE)
        if do_readapt.any():
            rids = do_readapt.nonzero(as_tuple=False).squeeze(-1)
            self._readapt(rids, q_mj[rids])

        self.pol_k = torch.where(active_mask, self.pol_k + 1, self.pol_k)
        return target_s

    def _merge_pending(self, mids: torch.Tensor) -> None:
        self.pend_valid[mids] = False
        cur = self.mot_frame[mids]
        fgen = self.pend_fgen[mids]
        old_T = self.mot_T[mids]
        new_T = self.pend_T[mids]
        length = fgen - cur + new_T
        valid = length > 0
        if not valid.any():
            return
        if not valid.all():
            mids = mids[valid]
            cur, fgen, old_T, new_T, length = cur[valid], fgen[valid], old_T[valid], new_T[valid], length[valid]
        length = length.clamp(max=T_MOT_MAX)
        start = (fgen - cur).clamp(min=0).unsqueeze(1)  # (K, 1)
        f_old = (self._f80_long + cur.unsqueeze(1)).clamp(min=0).clamp(max=(old_T - 1).unsqueeze(1))
        f_new = (self._f80_long + cur.unsqueeze(1) - fgen.unsqueeze(1)).clamp(min=0).clamp(max=(new_T - 1).unsqueeze(1))
        w = ((self._f80 - start.float()) / float(S.BLEND_FRAMES)).clamp(0.0, 1.0)
        w0 = (1.0 - w).unsqueeze(-1)
        w1 = w.unsqueeze(-1)

        m2 = mids.unsqueeze(1)
        oq = self.mot_q[m2, f_old]
        odq = self.mot_dq[m2, f_old]
        opos = self.mot_pos[m2, f_old]
        oquat = self.mot_quat[m2, f_old]
        nq = self.pend_q[m2, f_new]
        ndq = self.pend_dq[m2, f_new]
        npos = self.pend_pos[m2, f_new]
        nquat = self.pend_quat[m2, f_new]

        self.mot_q[mids] = w0 * oq + w1 * nq
        self.mot_dq[mids] = w0 * odq + w1 * ndq
        self.mot_pos[mids] = w0 * opos + w1 * npos
        self.mot_quat[mids] = slerp_t(oquat, nquat, w)
        self.mot_T[mids] = length
        self.mot_frame[mids] = 0
        self.readapt_stored[mids] = False

    def _readapt(self, rids: torch.Tensor, q_meas_mj: torch.Tensor) -> None:
        f = self.mot_frame[rids]
        legs = self.mot_q[rids, f, :12]  # (K, 12)
        not_stored = ~self.readapt_stored[rids]
        if not_stored.any():
            ns_ids = rids[not_stored]
            self.readapt_orig[ns_ids] = legs[not_stored]
            self.readapt_stored[ns_ids] = True
            self.readapt_state[ns_ids] = 0
        err = (legs - q_meas_mj[:, :12]).abs().mean(dim=-1)
        s = self.readapt_state[rids]
        s_new = s.clone()
        is0 = s == 0
        s_new = torch.where(is0 & (err > S.ADAPT_TRIGGER), torch.ones_like(s), s_new)
        s_new = torch.where(is0 & (err <= S.ADAPT_TRIGGER) & (err < S.RECOVER_TRIGGER), torch.full_like(s, 2), s_new)
        s_new = torch.where((s == 1) & (err < S.ADAPT_STOP), torch.zeros_like(s), s_new)
        s_new = torch.where((s == 2) & (err > S.ADAPT_TRIGGER), torch.ones_like(s), s_new)
        self.readapt_state[rids] = s_new
        adap = s_new == 1
        rec = s_new == 2
        new_legs = torch.where(
            adap.unsqueeze(-1), 0.98 * legs + 0.02 * q_meas_mj[:, :12],
            torch.where(rec.unsqueeze(-1), 0.98 * legs + 0.02 * self.readapt_orig[rids], legs),
        )
        self.mot_q[rids, f, :12] = new_legs
