#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
# SPDX-License-Identifier: MIT
"""Zero-Dependency Windows 11 ARM64 PC Model Builder for FSR4 on Snapdragon Hexagon HTP.

Derived from puzzled-pancake/fsr4-hexagon (MIT License) and adapted for Windows 11 ARM64 PC:
  - 100% pure Python 3 standard library (zero numpy/onnx pip dependencies required).
  - Generates 720p (640x360->1280x720), 1080p (960x540->1920x1080), and
    1440p QHD (1280x720->2560x1440) static-shape NHWC UINT8 QDQ ONNX models.
  - Exports pass0_wb.raw (1,056 bytes, MD5-verified) and quant_meta.json directly into
    SnapRYU's npu/fsr4 directory.
  - Uses strictly canonical HTP-native QDQ units:
      * k2s2 strided convs decomposed into k3s2p1
      * group=2 partial convs expanded into dense group=1 3x3 convs
      * multi-scale pw_contract / ConvTranspose outputs split per scale half (zero unquantized Slice)
      * Conv -> Relu -> Q -> DQ fusion order and pre-Add QDQ on all residual branches
    so Windows ONNX Runtime QNN EP (QnnHtp.dll) compiles 100% of the graph onto
    Hexagon V73/V81 with session.disable_cpu_ep_fallback=1, O=3, and 8 MB VTCM.

Note: Proprietary AMD FSR4 weights are NEVER shipped in this repository; this
script extracts them locally from a FidelityFX SDK 2.0.0 / FSR 4.0.2 checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

S_OUT_DEFAULT = 0.303211569786
PASS0_MD5_CONTRACT = "0915f25de428aaeee396701e3abfd341"

PC_TIERS: dict[str, tuple[int, int, int, int]] = {
    "720p": (640, 360, 1280, 720),
    "1080p": (960, 540, 1920, 1080),
    "1440p": (1280, 720, 2560, 1440),
}

# ONNX TensorProto.DataType constants
TP_FLOAT = 1
TP_UINT8 = 2
TP_INT8 = 3
TP_INT64 = 7

# ONNX AttributeProto.AttributeType constants
ATTR_INT = 2
ATTR_INTS = 7

HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
DECL_RE = re.compile(
    r"const (QuantizedTensor\d\w+|Tensor\d\w+)<(?:[^<>]|<[^<>]*>)*>\s+(\w+) = \{\s*"
    r"uint([34])\(([^)]*)\), // logicalSize(.*?)\};",
    re.S,
)
UINT_RE = re.compile(r"uint[34]\(([^)]*)\)")
FLOAT_RE = re.compile(r"(-?\d+\.\d+(?:e-?\d+)?|-?\d+e-?\d+)")

BIN_TENSORS = [
    ("encoder3_downscale_conv_w", 9856, [2, 2, 32, 64], [32, 64, 1, 128], "NHWC"),
    ("bottleneck_rb0_spatial_w", 18048, [3, 3, 16, 32], [16, 48, 1, 144], "NHWC"),
    ("bottleneck_rb0_pw_expand_w", 22656, [1, 1, 64, 128], [64, 64, 1, 64], "NHWC"),
    ("bottleneck_rb0_pw_contract_w", 30848, [1, 1, 128, 64], [128, 128, 1, 128], "NHWC"),
    ("bottleneck_rb1_spatial_w", 39040, [3, 3, 16, 32], [16, 48, 1, 144], "NHWC"),
    ("bottleneck_rb1_pw_expand_w", 43648, [1, 1, 64, 128], [64, 64, 1, 64], "NHWC"),
    ("bottleneck_rb1_pw_contract_w", 51840, [1, 1, 128, 64], [128, 128, 1, 128], "NHWC"),
    ("bottleneck_rb2_spatial_w", 60032, [3, 3, 16, 32], [16, 48, 1, 144], "NHWC"),
    ("bottleneck_rb2_pw_expand_w", 64640, [1, 1, 64, 128], [64, 64, 1, 64], "NHWC"),
    ("bottleneck_rb2_pw_contract_w", 72832, [1, 1, 128, 64], [128, 128, 1, 128], "NHWC"),
    ("bottleneck_upscale_convT_w", 81024, [2, 2, 32, 64], [2048, 4096, 64, 1], "HWCN"),
]


@dataclass(frozen=True)
class RawTensor:
    shape: tuple[int, ...]
    data: bytes  # Signed int8 bytes (two's complement) for weights, or packed <f4 for biases


class ProtoWriter:
    """Minimal pure-Python protobuf wire encoder for ONNX ModelProto (ir_version=8, opset=17)."""

    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def varint(self, v: int) -> None:
        if v < 0:
            v &= (1 << 64) - 1
        while v >= 0x80:
            self.buf.append((v & 0x7F) | 0x80)
            v >>= 7
        self.buf.append(v)

    def tag(self, field: int, wire: int) -> None:
        self.varint((field << 3) | wire)

    def int64_field(self, field: int, v: int) -> None:
        self.tag(field, 0)
        self.varint(v)

    def packed_int64_field(self, field: int, vals: list[int] | tuple[int, ...]) -> None:
        if not vals:
            return
        sub = ProtoWriter()
        for v in vals:
            sub.varint(v)
        self.bytes_field(field, sub.buf)

    def bytes_field(self, field: int, data: bytes | bytearray | memoryview) -> None:
        self.tag(field, 2)
        self.varint(len(data))
        self.buf.extend(data)

    def string_field(self, field: int, s: str) -> None:
        self.bytes_field(field, s.encode("utf-8"))

    def submsg(self, field: int, sub: ProtoWriter) -> None:
        self.bytes_field(field, sub.buf)


def encode_tensor_proto(name: str, data_type: int, dims: tuple[int, ...], raw_data: bytes) -> ProtoWriter:
    tp = ProtoWriter()
    for d in dims:
        tp.int64_field(1, d)
    tp.int64_field(2, data_type)
    tp.string_field(8, name)
    tp.bytes_field(9, raw_data)
    return tp


def encode_value_info_proto(name: str, elem_type: int, dims: list[int]) -> ProtoWriter:
    shape = ProtoWriter()
    for d in dims:
        dim = ProtoWriter()
        dim.int64_field(1, d)
        shape.submsg(1, dim)
    tt = ProtoWriter()
    tt.int64_field(1, elem_type)
    tt.submsg(2, shape)
    ty = ProtoWriter()
    ty.submsg(1, tt)
    vi = ProtoWriter()
    vi.string_field(1, name)
    vi.submsg(2, ty)
    return vi


def encode_attr_int(name: str, val: int) -> ProtoWriter:
    a = ProtoWriter()
    a.string_field(1, name)
    a.int64_field(3, val)
    a.int64_field(20, ATTR_INT)
    return a


def encode_attr_ints(name: str, vals: list[int]) -> ProtoWriter:
    a = ProtoWriter()
    a.string_field(1, name)
    for v in vals:
        a.int64_field(8, v)
    a.int64_field(20, ATTR_INTS)
    return a


def encode_node_proto(
    op_type: str, inputs: list[str], outputs: list[str], node_name: str, attrs: dict[str, int | list[int]]
) -> ProtoWriter:
    n = ProtoWriter()
    for inp in inputs:
        n.string_field(1, inp)
    for out in outputs:
        n.string_field(2, out)
    n.string_field(3, node_name)
    n.string_field(4, op_type)
    for k, v in attrs.items():
        if isinstance(v, int):
            n.submsg(5, encode_attr_int(k, v))
        else:
            n.submsg(5, encode_attr_ints(k, v))
    return n


def parse_arrays(text: str) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for m in re.finditer(r"static const uint (\w+)_dwords\[(\d+)\] = \{(.*?)\};", text, re.S):
        name, n, body = m.group(1), int(m.group(2)), m.group(3)
        dwords = [int(h, 16) for h in HEX_RE.findall(body)]
        if len(dwords) != n:
            raise RuntimeError(f"{name}: dword count {len(dwords)} != {n}")
        out[name] = struct.pack(f"<{n}I", *dwords)
    return out


def parse_decls(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for m in DECL_RE.finditer(text):
        typ, name, _, logical, body = m.groups()
        tuples = UINT_RE.findall(body)
        floats = FLOAT_RE.findall(body)
        d: dict = {"type": typ, "logical": [int(v) for v in logical.split(",")]}
        for k, t in zip(
            ["sliceStart", "sliceSize", "storageSize", "strides", "padBegin", "padEnd"], tuples
        ):
            d[k] = [int(v) for v in t.split(",")]
        d["scale"] = float(floats[0]) if floats else None
        out[name] = d
    return out


def parse_calls(text: str) -> list[dict]:
    pat = re.compile(
        r"(ConvNextBlock|FasterNetBlock<\d+,\s*\d+>|FNB_CT2D_ADD<\d+,\s*\d+>|"
        r"FusedConv2D_k2s2b_QuantizedOutput|FusedConv2D_DW_Conv2D_PW_Relu_Conv2D_Add_ConvTranspose2D)"
        r"\((-?\d+\.\d+(?:e-?\d+)?(?:,\s*-?\d+\.\d+(?:e-?\d+)?)*)",
        re.S,
    )
    return [
        {"op": m.group(1), "args": [float(a) for a in m.group(2).split(",")]}
        for m in pat.finditer(text)
    ]


def to_oihw(raw: bytes, logical: list[int], strides: list[int], layout: str) -> RawTensor:
    w, h, c, n = logical
    if len(raw) != w * h * c * n:
        raise RuntimeError(f"Weight byte length {len(raw)} != {w * h * c * n}")
    if layout == "NHWC":
        if strides != [c, w * c, 1, h * w * c]:
            raise RuntimeError(f"Unexpected NHWC strides {strides}")
        out = bytearray(n * c * h * w)
        for ni in range(n):
            n_src = ni * h * w * c
            n_dst = ni * c * h * w
            for ky in range(h):
                for kx in range(w):
                    src_base = n_src + (ky * w + kx) * c
                    hw_off = ky * w + kx
                    hw_stride = h * w
                    for ci in range(c):
                        out[n_dst + ci * hw_stride + hw_off] = raw[src_base + ci]
        return RawTensor((n, c, h, w), bytes(out))

    # HWCN -> [N(cin), C(cout), H(ky), W(kx)] (ConvTranspose weight order)
    if strides != [c * n, w * c * n, n, 1]:
        raise RuntimeError(f"Unexpected HWCN strides {strides}")
    out = bytearray(n * c * h * w)
    hw_stride = h * w
    for ky in range(h):
        for kx in range(w):
            hw_off = ky * w + kx
            for cout in range(c):
                src_base = ((ky * w + kx) * c + cout) * n
                for cin in range(n):
                    out[(cin * c + cout) * hw_stride + hw_off] = raw[src_base + cin]
    return RawTensor((n, c, h, w), bytes(out))


def slice_oihw_out(t: RawTensor, start_o: int, end_o: int) -> RawTensor:
    o, ci, kh, kw = t.shape
    assert 0 <= start_o < end_o <= o
    elem_per_o = ci * kh * kw
    return RawTensor((end_o - start_o, ci, kh, kw), t.data[start_o * elem_per_o : end_o * elem_per_o])


def slice_iohw_out(t: RawTensor, start_o: int, end_o: int) -> RawTensor:
    """Slice ConvTranspose weights [Cin, Cout, kH, kW] along axis=1 (Cout)."""
    cin, cout, kh, kw = t.shape
    assert 0 <= start_o < end_o <= cout
    sub_cout = end_o - start_o
    kk = kh * kw
    out = bytearray(cin * sub_cout * kk)
    for ci in range(cin):
        src_off = (ci * cout + start_o) * kk
        dst_off = (ci * sub_cout) * kk
        out[dst_off : dst_off + sub_cout * kk] = t.data[src_off : src_off + sub_cout * kk]
    return RawTensor((cin, sub_cout, kh, kw), bytes(out))


def pad_k2s2_to_k3s2p1(t: RawTensor) -> RawTensor:
    """Place [O, Cin, 2, 2] into [:, :, 1:3, 1:3] of zero-filled [O, Cin, 3, 3]."""
    o, ci, kh, kw = t.shape
    assert (kh, kw) == (2, 2)
    out = bytearray(o * ci * 9)  # 0x00 in signed int8 == 0
    for oi in range(o):
        for cii in range(ci):
            s = (oi * ci + cii) * 4
            d = (oi * ci + cii) * 9
            out[d + 4] = t.data[s + 0]  # (1, 1)
            out[d + 5] = t.data[s + 1]  # (1, 2)
            out[d + 7] = t.data[s + 2]  # (2, 1)
            out[d + 8] = t.data[s + 3]  # (2, 2)
    return RawTensor((o, ci, 3, 3), bytes(out))


def expand_group2_to_dense(t: RawTensor) -> RawTensor:
    """Expand group=2 spatial conv [O, Ci, 3, 3] into dense group=1 [O, 2*Ci, 3, 3]."""
    o, ci, kh, kw = t.shape
    assert (kh, kw) == (3, 3) and o % 2 == 0
    og = o // 2
    kk = 9
    out = bytearray(o * (2 * ci) * kk)
    for oi in range(og):
        src = oi * ci * kk
        dst = oi * (2 * ci) * kk
        out[dst : dst + ci * kk] = t.data[src : src + ci * kk]
    for oi in range(og, o):
        src = oi * ci * kk
        dst = (oi * (2 * ci) + ci) * kk
        out[dst : dst + ci * kk] = t.data[src : src + ci * kk]
    return RawTensor((o, 2 * ci, 3, 3), bytes(out))


def slice_f32_bias(b: RawTensor, start: int, end: int) -> RawTensor:
    return RawTensor((end - start,), b.data[start * 4 : end * 4])


def f16_bytes_to_f32_tensor(raw: bytes) -> RawTensor:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}e", raw)
    return RawTensor((n,), struct.pack(f"<{n}f", *vals))


def extract_sdk_layers(sdk_root: Path) -> dict:
    fsr4_dir = sdk_root / "Kits" / "FidelityFX" / "upscalers" / "fsr4"
    sh_dir = fsr4_dir / "internal" / "shaders" / "fsr4_model_v07_i8_quality"
    if not (sh_dir / "initializers.bin").is_file():
        raise FileNotFoundError(
            f"Could not find fsr4_model_v07_i8_quality under {sh_dir}. "
            "Pass your FidelityFX SDK 2.0.0 / FSR 4.0.2 root via --sdk-root."
        )

    bin_data = (sh_dir / "initializers.bin").read_bytes()
    if len(bin_data) != 89216:
        raise RuntimeError(f"Unexpected initializers.bin size {len(bin_data)} (expected 89216)")
    scale_table = [struct.unpack_from("<f", bin_data, i * 128)[0] for i in range(77)]

    passes_text = (sh_dir / "passes_1080.hlsl").read_text(encoding="utf-8")
    post_text = (sh_dir / "post.hlsl").read_text(encoding="utf-8")
    pre_text = (sh_dir / "pre.hlsl").read_text(encoding="utf-8")

    arrays: dict[str, bytes] = {}
    arrays.update(parse_arrays(passes_text))
    arrays.update({f"post.{k}": v for k, v in parse_arrays(post_text).items()})
    arrays.update({f"pre.{k}": v for k, v in parse_arrays(pre_text).items()})

    decls = parse_decls(passes_text)
    decls.update({f"post.{k}": v for k, v in parse_decls(post_text).items()})
    calls = parse_calls(passes_text) + parse_calls(post_text)
    if len(calls) != 13:
        raise RuntimeError(f"Expected 13 operator call sites, got {len(calls)}")

    i8_weights: dict[str, bytes] = {}
    f16_biases: dict[str, bytes] = {}
    pass0_w_raw: bytes | None = None
    for name, raw_dw in arrays.items():
        if "weight_quant" in name and not name.startswith("pre."):
            i8_weights[name] = raw_dw
        elif "_bias" in name:
            f16_biases[name] = raw_dw
        elif name == "pre.embedded_encoder1_DownscaleStridedConv2x2_downscale_conv_weight":
            pass0_w_raw = raw_dw

    if pass0_w_raw is None:
        raise RuntimeError("Missing pass0 downscale_conv_weight in pre.hlsl")

    # Build [f, ky, kx, c] fp16 weights (1024 bytes) + fp16 bias (32 bytes)
    # Matches gen_seeds.py contract MD5 0915f25de428aaeee396701e3abfd341 and vulkan_fsr4_npu_pre.comp
    pass0_w_fkyxc = bytearray(16 * 2 * 2 * 8 * 2)
    dst_pos = 0
    for f in range(16):
        for ky in range(2):
            for kx in range(2):
                for c in range(8):
                    dword_idx = (f * 4 + kx + 2 * ky) * 4 + (c // 2)
                    src_u16 = dword_idx * 2 + (c % 2)
                    pass0_w_fkyxc[dst_pos : dst_pos + 2] = pass0_w_raw[
                        src_u16 * 2 : src_u16 * 2 + 2
                    ]
                    dst_pos += 2

    m_scale = re.search(r"downscale_quantizationScale = (-?[\d.e-]+);", pre_text)
    pass0_scale = float(m_scale.group(1)) if m_scale else float(scale_table[0])
    pass0_b_raw = f16_biases["pre.embedded_encoder1_DownscaleStridedConv2x2_downscale_conv_bias"]

    L: dict = {}
    for name, off, logical, strides, layout in BIN_TENSORS:
        nbytes = math.prod(logical)
        L[name] = to_oihw(bin_data[off : off + nbytes], logical, strides, layout)

    for name, raw_i8 in i8_weights.items():
        cands = [
            d
            for dn, d in decls.items()
            if dn.replace("post.", "") == name.replace("post.", "")
            and d["type"].startswith("QuantizedTensor4i8")
        ]
        d = cands[0]
        w, h, c, n = d["logical"]
        if d["strides"] == [c, w * c, 1, h * w * c]:
            L[name] = to_oihw(raw_i8, d["logical"], d["strides"], "NHWC")
        else:
            L[name] = to_oihw(raw_i8, d["logical"], d["strides"], "HWCN")

    for name, b_raw in f16_biases.items():
        L[f"bias__{name}"] = f16_bytes_to_f32_tensor(b_raw)

    decl_scale = {
        dn.replace("post.", ""): d["scale"] for dn, d in decls.items() if d.get("scale") is not None
    }
    binmap = {
        "encoder3_downscale_conv_w": 28,
        "bottleneck_rb0_spatial_w": 31,
        "bottleneck_rb0_pw_expand_w": 32,
        "bottleneck_rb0_pw_contract_w": 34,
        "bottleneck_rb1_spatial_w": 37,
        "bottleneck_rb1_pw_expand_w": 38,
        "bottleneck_rb1_pw_contract_w": 40,
        "bottleneck_rb2_spatial_w": 43,
        "bottleneck_rb2_pw_expand_w": 44,
        "bottleneck_rb2_pw_contract_w": 46,
        "bottleneck_upscale_convT_w": 48,
    }
    for k, idx in binmap.items():
        L[f"scale__{k}"] = float(scale_table[idx])

    q_sfx = "_quant_export_handler_QuantizeLinear_output_0"
    emb = lambda mod, part: f"embedded__{mod}_{part}{q_sfx}"
    bias_k = lambda mod, part: f"bias__embedded_{mod}_{part}_bias"

    cnb_mods = [
        ("encoder2_ResidualBlock_0_body", "encoder2_RB0"),
        ("encoder2_ResidualBlock_1_body", "encoder2_RB1"),
        ("decoder2_ResidualBlock_1_body", "decoder2_RB1"),
        ("decoder2_ResidualBlock_2_body", "decoder2_ResidualBlock_2"),
    ]
    for mod, short in cnb_mods:
        L[f"{short}_conv_dw_weight"] = L[emb(mod, "conv_dw_weight")]
        L[f"{short}_conv_dw_bias"] = L[bias_k(mod, "conv_dw")]
        L[f"scale__{short}_conv_dw"] = decl_scale[emb(mod, "conv_dw_weight")]
        for p in ("pw_expand", "pw_contract"):
            L[f"{short}_{p}_weight"] = L[emb(mod, f"conv_{p}_weight")]
            L[f"{short}_{p}_bias"] = L[bias_k(mod, f"conv_{p}")]
            L[f"scale__{short}_{p}"] = decl_scale[emb(mod, f"conv_{p}_weight")]

    fnb_mods = {
        "encoder3_ResidualBlock_0": (
            "embedded__encoder3_ResidualBlock_0_body_spatial_mixing_partial_conv",
            "encoder3_ResidualBlock_0_body",
        ),
        "encoder3_ResidualBlock_1": (
            "embedded__encoder3_ResidualBlock_1_body_spatial_mixing_partial_conv",
            "encoder3_ResidualBlock_1_body",
        ),
        "bottleneck_ResidualBlock_0": ("bottleneck_rb0", "bottleneck_ResidualBlock_0_body"),
        "bottleneck_ResidualBlock_1": ("bottleneck_rb1", "bottleneck_ResidualBlock_1_body"),
        "bottleneck_ResidualBlock_2": ("bottleneck_rb2", "bottleneck_ResidualBlock_2_body"),
        "decoder3_ResidualBlock_1": (
            "embedded__decoder3_ResidualBlock_1_body_spatial_mixing_partial_conv",
            "decoder3_ResidualBlock_1_body",
        ),
        "decoder3_ResidualBlock_2": (
            "embedded__decoder3_ResidualBlock_2_body_spatial_mixing_partial_conv",
            "decoder3_ResidualBlock_2_body",
        ),
    }
    for mod, (sp_key, bias_mod) in fnb_mods.items():
        if sp_key.startswith("bottleneck_rb"):
            L[f"{mod}_spatial_weight"] = L[f"{sp_key}_spatial_w"]
            L[f"scale__{mod}_spatial"] = L[f"scale__{sp_key}_spatial_w"]
            L[f"{mod}_pw_expand_weight"] = L[f"{sp_key}_pw_expand_w"]
            L[f"scale__{mod}_pw_expand"] = L[f"scale__{sp_key}_pw_expand_w"]
            L[f"{mod}_pw_contract_weight"] = L[f"{sp_key}_pw_contract_w"]
            L[f"scale__{mod}_pw_contract"] = L[f"scale__{sp_key}_pw_contract_w"]
        else:
            L[f"{mod}_spatial_weight"] = L[f"{sp_key}_weight{q_sfx}"]
            L[f"scale__{mod}_spatial"] = decl_scale[f"{sp_key}_weight{q_sfx}"]
            L[f"{mod}_pw_expand_weight"] = L[emb(bias_mod, "pw_expand_weight")]
            L[f"scale__{mod}_pw_expand"] = decl_scale[emb(bias_mod, "pw_expand_weight")]
            L[f"{mod}_pw_contract_weight"] = L[emb(bias_mod, "pw_contract_weight")]
            L[f"scale__{mod}_pw_contract"] = decl_scale[emb(bias_mod, "pw_contract_weight")]
        for p, sfx in (
            ("spatial", "spatial_mixing_partial_conv"),
            ("pw_expand", "pw_expand"),
            ("pw_contract", "pw_contract"),
        ):
            L[f"{mod}_{p}_bias"] = L[f"bias__embedded_{bias_mod}_{sfx}_bias"]

    L["enc2_ds_weight"] = L[emb("encoder2_DownscaleStridedConv2x2", "downscale_conv_weight")]
    L["enc2_ds_bias"] = L[bias_k("encoder2_DownscaleStridedConv2x2", "downscale_conv")]
    L["scale__enc2_ds"] = decl_scale[emb("encoder2_DownscaleStridedConv2x2", "downscale_conv_weight")]
    L["enc3_ds_weight"] = L["encoder3_downscale_conv_w"]
    L["enc3_ds_bias"] = L["bias__embedded_encoder3_DownscaleStridedConv2x2_downscale_conv_bias"]
    L["scale__enc3_ds"] = float(scale_table[28])

    L["bottleneck_ct_weight"] = L["bottleneck_upscale_convT_w"]
    L["bottleneck_ct_bias"] = L["bias__embedded_bottleneck_UpscaleConvTranspose2x2_upscale_conv_bias"]
    L["scale__bottleneck_ct"] = float(scale_table[48])

    dec3_ct_k = f"embedded_hwcn__decoder3_UpscaleConvTranspose2x2_upscale_conv_weight{q_sfx}"
    L["dec3_ct_weight"] = L[dec3_ct_k]
    L["dec3_ct_bias"] = L["bias__embedded_decoder3_UpscaleConvTranspose2x2_upscale_conv_bias"]
    L["scale__dec3_ct"] = decl_scale[dec3_ct_k]

    dec2_ct_k = f"embedded_hwcn__decoder2_UpscaleConvTranspose2x2_upscale_conv_weight{q_sfx}"
    L["dec2_ct_weight"] = L[dec2_ct_k]
    L["dec2_ct_bias"] = L["bias__embedded_decoder2_UpscaleConvTranspose2x2_upscale_conv_bias"]
    L["scale__dec2_ct"] = decl_scale[dec2_ct_k]

    L["_calls"] = calls
    L["_pass0_blob"] = bytes(pass0_w_fkyxc) + pass0_b_raw
    L["_pass0_scale"] = float(scale_table[0]) if scale_table[0] > 0 else pass0_scale
    L["_s_in"] = 0.014884727075695992
    return L


def write_pass0_and_meta(L: dict, out_dir: Path) -> None:
    blob: bytes = L["_pass0_blob"]
    if len(blob) != 1056:
        raise RuntimeError(f"pass0_wb.raw unexpected size {len(blob)} (expected 1056)")
    md5 = hashlib.md5(blob).hexdigest()
    if md5 != PASS0_MD5_CONTRACT:
        raise RuntimeError(
            f"pass0_wb.raw MD5 mismatch: got {md5}, expected {PASS0_MD5_CONTRACT}"
        )
    (out_dir / "pass0_wb.raw").write_bytes(blob)
    print(f"[OK] Wrote {out_dir / 'pass0_wb.raw'} (1056 bytes, contract-exact md5={md5})")

    meta = {
        "model": "fsr4_model_v07_i8_quality",
        "platform": "windows_arm64_hexagon_htp_pc",
        "io_dtype": "uint8",
        "pass0_scale": float(L["_pass0_scale"]),
        "s_in": float(L["_s_in"]),
        "s_out": S_OUT_DEFAULT,
    }
    (out_dir / "quant_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {out_dir / 'quant_meta.json'}")


def i8_bytes_to_u8_zp128(data: bytes) -> bytes:
    return bytes(b ^ 0x80 for b in data)


def build_pc_qdq_nhwc_onnx_bytes(L: dict, lr_w: int, lr_h: int, tag: str) -> bytes:
    os_w, os_h = lr_w * 2, lr_h * 2
    nodes: list[ProtoWriter] = []
    inits: list[ProtoWriter] = []
    seq = 0

    def nm(prefix: str) -> str:
        nonlocal seq
        seq += 1
        return f"{prefix}_{seq}"

    def add_init(dt: int, shape: tuple[int, ...], raw: bytes) -> str:
        name = nm("init")
        inits.append(encode_tensor_proto(name, dt, shape, raw))
        return name

    def init_f32_scalar(val: float) -> str:
        return add_init(TP_FLOAT, (), struct.pack("<f", val))

    def init_i64_1d(val: int) -> str:
        return add_init(TP_INT64, (1,), struct.pack("<q", val))

    def add_node(op: str, inputs: list[str], out_name: str | None = None, **attrs) -> str:
        y = out_name or nm(op.lower())
        nodes.append(encode_node_proto(op, inputs, [y], nm(f"n_{op.lower()}"), attrs))
        return y

    zp_u8 = add_init(TP_UINT8, (), b"\x80")  # uint8(128)

    def dq(xq: str, scale: float) -> str:
        return add_node("DequantizeLinear", [xq, init_f32_scalar(scale), zp_u8])

    def q(xf: str, scale: float, out_name: str | None = None) -> str:
        return add_node("QuantizeLinear", [xf, init_f32_scalar(scale), zp_u8], out_name=out_name)

    def qdq(xf: str, scale: float) -> str:
        return dq(q(xf, scale), scale)

    def dqw(w_i8: RawTensor, scale: float) -> str:
        w_u8 = add_init(TP_UINT8, w_i8.shape, i8_bytes_to_u8_zp128(w_i8.data))
        return add_node("DequantizeLinear", [w_u8, init_f32_scalar(scale), zp_u8])

    def conv(x_dq: str, w_dq: str, bias_f32: RawTensor, k: int = 1, s: int = 1, p: int = 0) -> str:
        b_init = add_init(TP_FLOAT, bias_f32.shape, bias_f32.data)
        attrs: dict[str, int | list[int]] = {"kernel_shape": [k, k], "strides": [s, s]}
        if p:
            attrs["pads"] = [p, p, p, p]
        return add_node("Conv", [x_dq, w_dq, b_init], **attrs)

    def conv_t(x_dq: str, w_dq: str, bias_f32: RawTensor) -> str:
        b_init = add_init(TP_FLOAT, bias_f32.shape, bias_f32.data)
        return add_node("ConvTranspose", [x_dq, w_dq, b_init], kernel_shape=[2, 2], strides=[2, 2])

    def slice_ch_q(xq: str, scale: float, start: int, end: int) -> str:
        xd = dq(xq, scale)
        ys = add_node("Slice", [xd, init_i64_1d(start), init_i64_1d(end), init_i64_1d(1)])
        return q(ys, scale)

    # NHWC UINT8 input -> DQ -> Transpose(NHWC->NCHW) -> Q/DQ (cancels ORT QNN EP layout wrapper)
    s_in = float(L["_s_in"])
    x_nchw_q = q(add_node("Transpose", [dq("input", s_in)], perm=[0, 3, 1, 2]), s_in)

    def cnb(xq_in: str, xs: float, prefix: str, s_mid1: float, s_mid2: float, s_out: float):
        xd = dq(xq_in, xs)
        y = conv(
            xd,
            dqw(L[f"{prefix}_conv_dw_weight"], L[f"scale__{prefix}_conv_dw"]),
            L[f"{prefix}_conv_dw_bias"],
            k=3,
            p=1,
        )
        yd = qdq(y, s_mid1)
        y = conv(
            yd,
            dqw(L[f"{prefix}_pw_expand_weight"], L[f"scale__{prefix}_pw_expand"]),
            L[f"{prefix}_pw_expand_bias"],
            k=1,
        )
        # Canonical HTP QDQ: Conv -> Q/DQ -> Relu -> Q/DQ -> next Conv
        yd = qdq(add_node("Relu", [qdq(y, s_mid2)]), s_mid2)
        y = conv(
            yd,
            dqw(L[f"{prefix}_pw_contract_weight"], L[f"scale__{prefix}_pw_contract"]),
            L[f"{prefix}_pw_contract_bias"],
            k=1,
        )
        y = qdq(y, s_out)
        y = add_node("Add", [y, xd])
        return q(y, s_out), s_out

    def k2s2b(xq: str, xs: float, wkey: str, bkey: str, skey: str, q0: float, q1: float):
        xd = dq(xq, xs)
        wf: RawTensor = L[wkey]
        bf: RawTensor = L[bkey]
        cout = wf.shape[0]
        half = cout // 2
        outs = []
        for i, qf in enumerate((q0, q1)):
            wh = slice_oihw_out(wf, i * half, (i + 1) * half)
            w3 = pad_k2s2_to_k3s2p1(wh)
            bh = slice_f32_bias(bf, i * half, (i + 1) * half)
            y = conv(xd, dqw(w3, L[skey]), bh, k=3, s=2, p=1)
            outs.append(q(y, qf))
        return outs

    def fnb(
        xg: list[str],
        prefix: str,
        q0: float,
        q1: float,
        act: float,
        c_tot: int,
        variant: str,
        o0: float | None = None,
        o1: float | None = None,
        uniform_out: float | None = None,
    ):
        h0 = dq(xg[0], q0)
        h1 = dq(xg[1], q1)
        wsp: RawTensor = L[f"{prefix}_spatial_weight"]
        bsp: RawTensor = L[f"{prefix}_spatial_bias"]
        ssp: float = L[f"scale__{prefix}_spatial"]
        if variant == "64":
            y = conv(h0, dqw(expand_group2_to_dense(wsp), ssp), bsp, k=3, p=1)
        else:
            y = conv(h0, dqw(wsp, ssp), bsp, k=3, p=1)
        yd = qdq(y, q1)
        # Same-scale Concat(q1, q1) -> Q(q1) -> DQ(q1)
        cat_dq = qdq(add_node("Concat", [yd, h1], axis=1), q1)
        y_exp = conv(
            cat_dq,
            dqw(L[f"{prefix}_pw_expand_weight"], L[f"scale__{prefix}_pw_expand"]),
            L[f"{prefix}_pw_expand_bias"],
            k=1,
        )
        yd_act = qdq(add_node("Relu", [qdq(y_exp, act)]), act)

        w_pc: RawTensor = L[f"{prefix}_pw_contract_weight"]
        b_pc: RawTensor = L[f"{prefix}_pw_contract_bias"]
        s_pc: float = L[f"scale__{prefix}_pw_contract"]
        half = c_tot // 2
        w_pc0 = slice_oihw_out(w_pc, 0, half)
        w_pc1 = slice_oihw_out(w_pc, half, c_tot)
        b_pc0 = slice_f32_bias(b_pc, 0, half)
        b_pc1 = slice_f32_bias(b_pc, half, c_tot)

        if uniform_out is not None:
            y0 = qdq(conv(yd_act, dqw(w_pc0, s_pc), b_pc0, k=1), uniform_out)
            y1 = qdq(conv(yd_act, dqw(w_pc1, s_pc), b_pc1, k=1), uniform_out)
            a0 = qdq(add_node("Add", [y0, h0]), uniform_out)
            a1 = qdq(add_node("Add", [y1, h1]), uniform_out)
            return q(add_node("Concat", [a0, a1], axis=1), uniform_out), uniform_out

        assert o0 is not None and o1 is not None
        y0 = qdq(conv(yd_act, dqw(w_pc0, s_pc), b_pc0, k=1), o0)
        y1 = qdq(conv(yd_act, dqw(w_pc1, s_pc), b_pc1, k=1), o1)
        return [q(add_node("Add", [y0, h0]), o0), q(add_node("Add", [y1, h1]), o1)]

    def fnb_ct2d(
        xg: list[str],
        prefix: str,
        skip_q: str,
        skip_s: float,
        q0: float,
        q1: float,
        act: float,
        s_fnb: float,
        c_out: int,
        variant: str,
        wct_key: str,
        bct_key: str,
        sct_key: str,
        o0: float | None = None,
        o1: float | None = None,
        uniform_out: float | None = None,
    ):
        fnb_c = 64 if variant == "64" else 32
        yq, _ = fnb(xg, prefix, q0, q1, act, fnb_c, variant, uniform_out=s_fnb)
        yd = dq(yq, s_fnb)
        wct: RawTensor = L[wct_key]
        bct: RawTensor = L[bct_key]
        sct: float = L[sct_key]

        if uniform_out is not None:
            y = qdq(conv_t(yd, dqw(wct, sct), bct), uniform_out)
            y = add_node("Add", [y, dq(skip_q, skip_s)])
            return q(y, uniform_out), uniform_out

        assert o0 is not None and o1 is not None
        half = c_out // 2
        wct0 = slice_iohw_out(wct, 0, half)
        wct1 = slice_iohw_out(wct, half, c_out)
        bct0 = slice_f32_bias(bct, 0, half)
        bct1 = slice_f32_bias(bct, half, c_out)
        sk0_q = slice_ch_q(skip_q, skip_s, 0, half)
        sk1_q = slice_ch_q(skip_q, skip_s, half, c_out)
        y0 = qdq(conv_t(yd, dqw(wct0, sct), bct0), o0)
        y1 = qdq(conv_t(yd, dqw(wct1, sct), bct1), o1)
        return [
            q(add_node("Add", [y0, dq(sk0_q, skip_s)]), o0),
            q(add_node("Add", [y1, dq(sk1_q, skip_s)]), o1),
        ]

    c = [call["args"] for call in L["_calls"]]
    yq, ys = cnb(x_nchw_q, s_in, "encoder2_RB0", c[0][1], c[0][3], 0.01933070458471775)
    yq, ys = cnb(yq, ys, "encoder2_RB1", c[1][1], c[1][3], 0.02335178479552269)
    skip2 = (yq, ys)
    xg = k2s2b(yq, ys, "enc2_ds_weight", "enc2_ds_bias", "scale__enc2_ds", c[2][0], c[2][1])
    xg = fnb(
        xg, "encoder3_ResidualBlock_0", c[3][0], c[3][1], c[3][2], 32, "32", o0=c[3][3], o1=c[3][4]
    )
    yq5, ys5 = fnb(
        xg,
        "encoder3_ResidualBlock_1",
        c[4][0],
        c[4][1],
        c[4][2],
        32,
        "32",
        uniform_out=0.019347405061125755,
    )
    skip3 = (yq5, ys5)
    xg = k2s2b(yq5, ys5, "enc3_ds_weight", "enc3_ds_bias", "scale__enc3_ds", c[5][0], c[5][1])
    xg = fnb(
        xg,
        "bottleneck_ResidualBlock_0",
        c[6][0],
        c[6][1],
        c[6][2],
        64,
        "64",
        o0=c[6][3],
        o1=c[6][4],
    )
    xg = fnb(
        xg,
        "bottleneck_ResidualBlock_1",
        c[7][0],
        c[7][1],
        c[7][2],
        64,
        "64",
        o0=c[7][3],
        o1=c[7][4],
    )
    xg = fnb_ct2d(
        xg,
        "bottleneck_ResidualBlock_2",
        skip3[0],
        skip3[1],
        c[8][0],
        c[8][1],
        c[8][2],
        c[8][3],
        32,
        "64",
        "bottleneck_ct_weight",
        "bottleneck_ct_bias",
        "scale__bottleneck_ct",
        o0=c[8][4],
        o1=c[8][5],
    )
    xg = fnb(
        xg,
        "decoder3_ResidualBlock_1",
        c[9][0],
        c[9][1],
        c[9][2],
        32,
        "32",
        o0=c[9][3],
        o1=c[9][4],
    )
    yq11, ys11 = fnb_ct2d(
        xg,
        "decoder3_ResidualBlock_2",
        skip2[0],
        skip2[1],
        c[10][0],
        c[10][1],
        c[10][2],
        c[10][3],
        16,
        "32",
        "dec3_ct_weight",
        "dec3_ct_bias",
        "scale__dec3_ct",
        uniform_out=0.027206305414438248,
    )
    yq12, ys12 = cnb(yq11, ys11, "decoder2_RB1", c[11][1], c[11][3], 0.035173576325178146)
    yq13, ys13 = cnb(yq12, ys12, "decoder2_ResidualBlock_2", c[12][1], c[12][3], c[12][4])
    y_nchw = conv_t(dq(yq13, ys13), dqw(L["dec2_ct_weight"], L["scale__dec2_ct"]), L["dec2_ct_bias"])

    # Quantize to S_OUT_DEFAULT -> Transpose(NCHW->NHWC) -> Q(S_OUT_DEFAULT) -> "output"
    y_nchw_dq = qdq(y_nchw, S_OUT_DEFAULT)
    y_nhwc = add_node("Transpose", [y_nchw_dq], perm=[0, 2, 3, 1])
    q(y_nhwc, S_OUT_DEFAULT, out_name="output")

    graph = ProtoWriter()
    for nd in nodes:
        graph.submsg(1, nd)
    graph.string_field(2, f"fsr4_{tag}_pc")
    for ini in inits:
        graph.submsg(5, ini)
    graph.submsg(11, encode_value_info_proto("input", TP_UINT8, [1, lr_h, lr_w, 16]))
    graph.submsg(12, encode_value_info_proto("output", TP_UINT8, [1, os_h, os_w, 8]))

    opset = ProtoWriter()
    opset.string_field(1, "")
    opset.int64_field(2, 17)

    model = ProtoWriter()
    model.int64_field(1, 8)  # ir_version = 8
    model.string_field(2, "snapryu-fsr4-pc")
    model.submsg(7, graph)
    model.submsg(8, opset)
    return bytes(model.buf)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build PC Hexagon HTP FSR4 NPU artifacts for SnapRYU")
    ap.add_argument(
        "--sdk-root",
        default=os.environ.get("FIDELITYFX_SDK_ROOT", ""),
        help="Path to FidelityFX SDK 2.0.0 / FSR 4.0.2 root (or set FIDELITYFX_SDK_ROOT)",
    )
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[2] / "build" / "release" / "bin" / "npu" / "fsr4"),
        help="Destination folder for pass0_wb.raw, quant_meta.json, and QDQ ONNX models",
    )
    ap.add_argument(
        "--tiers",
        default="720p,1080p,1440p",
        help="Comma-separated PC tiers to generate (default: 720p,1080p,1440p)",
    )
    args = ap.parse_args()

    if not args.sdk_root:
        print(
            "ERROR: Pass --sdk-root <FidelityFX-SDK-2.0.0> or set FIDELITYFX_SDK_ROOT.",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting FSR4 INT8 Quality weights from {args.sdk_root} ...")
    L = extract_sdk_layers(Path(args.sdk_root))
    write_pass0_and_meta(L, out_dir)

    for tier_name in [t.strip().lower() for t in args.tiers.split(",") if t.strip()]:
        if tier_name not in PC_TIERS:
            raise ValueError(f"Unknown tier '{tier_name}' (valid: {', '.join(PC_TIERS)})")
        lr_w, lr_h, os_w, os_h = PC_TIERS[tier_name]
        print(f"Building PC Hexagon HTP QDQ NHWC ONNX [{tier_name}: {lr_w}x{lr_h} -> {os_w}x{os_h}] ...")
        onnx_bytes = build_pc_qdq_nhwc_onnx_bytes(L, lr_w, lr_h, tier_name)
        onnx_path = out_dir / f"fsr4_{tier_name}_qdq.onnx"
        onnx_path.write_bytes(onnx_bytes)
        print(f"[OK] Wrote {onnx_path} ({len(onnx_bytes):,} bytes)")

    print("\nAll PC FSR4 Hexagon HTP artifacts generated successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
