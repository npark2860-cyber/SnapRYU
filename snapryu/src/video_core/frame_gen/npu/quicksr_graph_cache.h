// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Zero-Python C++20 ONNX Protobuf dynamic resolution specializer & pure-C++ SHA-256 helper.
// Derived from npu-game-upscaler (MIT) graph_cache.cpp with zero external crypto dependencies:
// specializes static 3-channel RGB NCHW FP32 / AIMET QAT INT8 ONNX super-resolution models
// into fixed-resolution NHWC uint8-I/O graphs optimal for Qualcomm Hexagon HTP QNN compilation.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Vulkan::QuickSrDetail {

namespace detail {

// Compact pure-C++20 SHA-256 (FIPS 180-4) with zero external library dependencies.
class Sha256 {
public:
    void Update(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            m_buf[m_buf_len++] = data[i];
            if (m_buf_len == 64) {
                Transform(m_buf.data());
                m_bit_len += 512;
                m_buf_len = 0;
            }
        }
    }

    std::string FinalHex() {
        m_bit_len += static_cast<uint64_t>(m_buf_len) * 8ull;
        m_buf[m_buf_len++] = 0x80u;
        if (m_buf_len > 56) {
            while (m_buf_len < 64) {
                m_buf[m_buf_len++] = 0;
            }
            Transform(m_buf.data());
            m_buf_len = 0;
        }
        while (m_buf_len < 56) {
            m_buf[m_buf_len++] = 0;
        }
        for (int i = 7; i >= 0; --i) {
            m_buf[m_buf_len++] = static_cast<uint8_t>((m_bit_len >> (i * 8)) & 0xFFu);
        }
        Transform(m_buf.data());

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t word : m_state) {
            oss << std::setw(8) << word;
        }
        return oss.str();
    }

private:
    static constexpr uint32_t Rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void Transform(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> kK{
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = m_state[0], b = m_state[1], c = m_state[2], d = m_state[3];
        uint32_t e = m_state[4], f = m_state[5], g = m_state[6], h = m_state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kK[static_cast<size_t>(i)] + w[i];
            const uint32_t s0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        m_state[0] += a;
        m_state[1] += b;
        m_state[2] += c;
        m_state[3] += d;
        m_state[4] += e;
        m_state[5] += f;
        m_state[6] += g;
        m_state[7] += h;
    }

    std::array<uint32_t, 8> m_state{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::array<uint8_t, 64> m_buf{};
    size_t m_buf_len{0};
    uint64_t m_bit_len{0};
};

struct Span {
    const uint8_t* data{nullptr};
    size_t size{0};
};

inline bool ReadVarint(const uint8_t* data, size_t size, size_t& pos, uint64_t& out) noexcept {
    out = 0;
    int shift = 0;
    while (pos < size && shift < 64) {
        const uint8_t b = data[pos++];
        out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            return true;
        }
        shift += 7;
    }
    return false;
}

inline bool SkipField(const uint8_t* data, size_t size, size_t& pos, uint32_t wire_type,
                      Span& raw_payload) noexcept {
    const size_t start = pos;
    switch (wire_type) {
    case 0: {
        uint64_t dummy = 0;
        if (!ReadVarint(data, size, pos, dummy)) {
            return false;
        }
        raw_payload = {data + start, pos - start};
        return true;
    }
    case 1:
        if (pos + 8 > size) {
            return false;
        }
        pos += 8;
        raw_payload = {data + start, 8};
        return true;
    case 2: {
        uint64_t len = 0;
        if (!ReadVarint(data, size, pos, len) || pos + len > size) {
            return false;
        }
        raw_payload = {data + pos, static_cast<size_t>(len)};
        pos += static_cast<size_t>(len);
        return true;
    }
    case 5:
        if (pos + 4 > size) {
            return false;
        }
        pos += 4;
        raw_payload = {data + start, 4};
        return true;
    default:
        return false;
    }
}

inline void WriteVarint(std::vector<uint8_t>& dst, uint64_t v) {
    while (v >= 0x80u) {
        dst.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7u;
    }
    dst.push_back(static_cast<uint8_t>(v));
}

inline void WriteTag(std::vector<uint8_t>& dst, uint32_t field_num, uint32_t wire_type) {
    WriteVarint(dst, (static_cast<uint64_t>(field_num) << 3u) | wire_type);
}

inline void WriteBytesField(std::vector<uint8_t>& dst, uint32_t field_num, const uint8_t* data,
                            size_t size) {
    WriteTag(dst, field_num, 2);
    WriteVarint(dst, size);
    dst.insert(dst.end(), data, data + size);
}

inline void WriteStringField(std::vector<uint8_t>& dst, uint32_t field_num, const std::string& s) {
    WriteBytesField(dst, field_num, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline void WriteVarintField(std::vector<uint8_t>& dst, uint32_t field_num, uint64_t v) {
    WriteTag(dst, field_num, 0);
    WriteVarint(dst, v);
}

struct ParsedValueInfo {
    std::string name;
    int32_t elem_type{0};
    std::vector<int64_t> dims;
};

inline ParsedValueInfo ParseValueInfo(Span sp) {
    ParsedValueInfo vi;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!ReadVarint(sp.data, sp.size, pos, tag)) {
            break;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3u);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!SkipField(sp.data, sp.size, pos, wt, payload)) {
            break;
        }
        if (fnum == 1 && wt == 2) {
            vi.name.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 2 && wt == 2) {
            size_t tpos = 0;
            while (tpos < payload.size) {
                uint64_t ttag = 0;
                if (!ReadVarint(payload.data, payload.size, tpos, ttag)) {
                    break;
                }
                const uint32_t tf = static_cast<uint32_t>(ttag >> 3u);
                const uint32_t twt = static_cast<uint32_t>(ttag & 7u);
                Span tp{};
                if (!SkipField(payload.data, payload.size, tpos, twt, tp)) {
                    break;
                }
                if (tf == 1 && twt == 2) {
                    size_t cpos = 0;
                    while (cpos < tp.size) {
                        uint64_t ctag = 0;
                        if (!ReadVarint(tp.data, tp.size, cpos, ctag)) {
                            break;
                        }
                        const uint32_t cf = static_cast<uint32_t>(ctag >> 3u);
                        const uint32_t cwt = static_cast<uint32_t>(ctag & 7u);
                        Span cp{};
                        if (cf == 1 && cwt == 0) {
                            uint64_t et = 0;
                            if (!ReadVarint(tp.data, tp.size, cpos, et)) {
                                break;
                            }
                            vi.elem_type = static_cast<int32_t>(et);
                        } else if (cf == 2 && cwt == 2) {
                            if (!SkipField(tp.data, tp.size, cpos, cwt, cp)) {
                                break;
                            }
                            size_t spos = 0;
                            while (spos < cp.size) {
                                uint64_t stag = 0;
                                if (!ReadVarint(cp.data, cp.size, spos, stag)) {
                                    break;
                                }
                                const uint32_t sf = static_cast<uint32_t>(stag >> 3u);
                                const uint32_t swt = static_cast<uint32_t>(stag & 7u);
                                Span sp_dim{};
                                if (!SkipField(cp.data, cp.size, spos, swt, sp_dim)) {
                                    break;
                                }
                                if (sf == 1 && swt == 2) {
                                    int64_t dval = -1;
                                    size_t dpos = 0;
                                    while (dpos < sp_dim.size) {
                                        uint64_t dtag = 0;
                                        if (!ReadVarint(sp_dim.data, sp_dim.size, dpos, dtag)) {
                                            break;
                                        }
                                        const uint32_t df = static_cast<uint32_t>(dtag >> 3u);
                                        const uint32_t dwt = static_cast<uint32_t>(dtag & 7u);
                                        if (df == 1 && dwt == 0) {
                                            uint64_t v = 0;
                                            if (!ReadVarint(sp_dim.data, sp_dim.size, dpos, v)) {
                                                break;
                                            }
                                            dval = static_cast<int64_t>(v);
                                        } else {
                                            Span dummy{};
                                            if (!SkipField(sp_dim.data, sp_dim.size, dpos, dwt,
                                                           dummy)) {
                                                break;
                                            }
                                        }
                                    }
                                    vi.dims.push_back(dval);
                                }
                            }
                        } else {
                            if (!SkipField(tp.data, tp.size, cpos, cwt, cp)) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    return vi;
}

struct ParsedNode {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::string op_type;
    Span raw{};
};

inline ParsedNode ParseNode(Span sp) {
    ParsedNode n;
    n.raw = sp;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!ReadVarint(sp.data, sp.size, pos, tag)) {
            break;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3u);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!SkipField(sp.data, sp.size, pos, wt, payload)) {
            break;
        }
        if (fnum == 1 && wt == 2) {
            n.inputs.emplace_back(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 2 && wt == 2) {
            n.outputs.emplace_back(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 4 && wt == 2) {
            n.op_type.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        }
    }
    return n;
}

inline std::vector<uint8_t> RewriteNodeIo(Span raw_node, const std::string& old_in,
                                          const std::string& new_in, const std::string& old_out,
                                          const std::string& new_out) {
    std::vector<uint8_t> out;
    out.reserve(raw_node.size + 64);
    size_t pos = 0;
    while (pos < raw_node.size) {
        const size_t field_start = pos;
        uint64_t tag = 0;
        if (!ReadVarint(raw_node.data, raw_node.size, pos, tag)) {
            break;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3u);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!SkipField(raw_node.data, raw_node.size, pos, wt, payload)) {
            break;
        }
        if (fnum == 1 && wt == 2) {
            std::string s(reinterpret_cast<const char*>(payload.data), payload.size);
            WriteStringField(out, 1, (s == old_in) ? new_in : s);
        } else if (fnum == 2 && wt == 2) {
            std::string s(reinterpret_cast<const char*>(payload.data), payload.size);
            WriteStringField(out, 2, (s == old_out) ? new_out : s);
        } else {
            out.insert(out.end(), raw_node.data + field_start, raw_node.data + pos);
        }
    }
    return out;
}

inline std::vector<uint8_t> MakeValueInfo(const std::string& name, int32_t elem_type,
                                          const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape;
    for (int64_t d : dims) {
        std::vector<uint8_t> dim;
        WriteVarintField(dim, 1, static_cast<uint64_t>(d));
        WriteBytesField(shape, 1, dim.data(), dim.size());
    }
    std::vector<uint8_t> tensor_type;
    WriteVarintField(tensor_type, 1, static_cast<uint64_t>(elem_type));
    WriteBytesField(tensor_type, 2, shape.data(), shape.size());

    std::vector<uint8_t> type_proto;
    WriteBytesField(type_proto, 1, tensor_type.data(), tensor_type.size());

    std::vector<uint8_t> vi;
    WriteStringField(vi, 1, name);
    WriteBytesField(vi, 2, type_proto.data(), type_proto.size());
    return vi;
}

inline std::vector<uint8_t> MakeScalarFloatTensor(const std::string& name, float value) {
    std::vector<uint8_t> t;
    WriteVarintField(t, 2, 1); // TensorProto::FLOAT
    WriteStringField(t, 8, name);
    uint8_t raw[4];
    std::memcpy(raw, &value, 4);
    WriteBytesField(t, 9, raw, 4);
    return t;
}

inline std::vector<uint8_t> MakeScalarUint8Tensor(const std::string& name, uint8_t value) {
    std::vector<uint8_t> t;
    WriteVarintField(t, 2, 2); // TensorProto::UINT8
    WriteStringField(t, 8, name);
    WriteBytesField(t, 9, &value, 1);
    return t;
}

inline std::vector<uint8_t> MakeIntsAttribute(const std::string& name,
                                              const std::vector<int64_t>& vals) {
    std::vector<uint8_t> a;
    WriteStringField(a, 1, name);
    for (int64_t v : vals) {
        WriteVarintField(a, 8, static_cast<uint64_t>(v));
    }
    WriteVarintField(a, 20, 7); // AttributeProto::INTS
    return a;
}

inline std::vector<uint8_t> MakeSimpleNode(const std::string& op_type,
                                           const std::vector<std::string>& inputs,
                                           const std::vector<std::string>& outputs,
                                           const std::string& node_name,
                                           const std::vector<std::vector<uint8_t>>& attrs = {}) {
    std::vector<uint8_t> n;
    for (const auto& in : inputs) {
        WriteStringField(n, 1, in);
    }
    for (const auto& out : outputs) {
        WriteStringField(n, 2, out);
    }
    if (!node_name.empty()) {
        WriteStringField(n, 3, node_name);
    }
    WriteStringField(n, 4, op_type);
    for (const auto& a : attrs) {
        WriteBytesField(n, 5, a.data(), a.size());
    }
    return n;
}

inline std::vector<uint8_t> ReadFileBytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open ONNX file: " + path.string());
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Empty ONNX file: " + path.string());
    }
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) {
        throw std::runtime_error("Failed reading ONNX file: " + path.string());
    }
    return data;
}

struct ParsedModel {
    uint64_t ir_version{8};
    Span graph_raw{};
    std::vector<Span> opset_imports;
    std::vector<Span> metadata_props;
};

inline ParsedModel ParseModel(const std::vector<uint8_t>& buf) {
    ParsedModel m;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = 0;
        if (!ReadVarint(buf.data(), buf.size(), pos, tag)) {
            break;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3u);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fnum == 1 && wt == 0) {
            uint64_t v = 0;
            if (!ReadVarint(buf.data(), buf.size(), pos, v)) {
                break;
            }
            m.ir_version = v;
            continue;
        }
        Span payload{};
        if (!SkipField(buf.data(), buf.size(), pos, wt, payload)) {
            break;
        }
        if (fnum == 7 && wt == 2) {
            m.graph_raw = payload;
        } else if (fnum == 8 && wt == 2) {
            m.opset_imports.push_back(payload);
        } else if (fnum == 14 && wt == 2) {
            m.metadata_props.push_back(payload);
        }
    }
    if (!m.graph_raw.data || m.graph_raw.size == 0) {
        throw std::runtime_error("Invalid ONNX ModelProto: missing GraphProto");
    }
    return m;
}

struct ParsedGraph {
    std::vector<ParsedNode> nodes;
    std::string name;
    std::vector<Span> initializers;
    std::vector<ParsedValueInfo> inputs;
    std::vector<ParsedValueInfo> outputs;
};

inline ParsedGraph ParseGraph(Span sp) {
    ParsedGraph g;
    size_t pos = 0;
    while (pos < sp.size) {
        uint64_t tag = 0;
        if (!ReadVarint(sp.data, sp.size, pos, tag)) {
            break;
        }
        const uint32_t fnum = static_cast<uint32_t>(tag >> 3u);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        Span payload{};
        if (!SkipField(sp.data, sp.size, pos, wt, payload)) {
            break;
        }
        if (fnum == 1 && wt == 2) {
            g.nodes.push_back(ParseNode(payload));
        } else if (fnum == 2 && wt == 2) {
            g.name.assign(reinterpret_cast<const char*>(payload.data), payload.size);
        } else if (fnum == 5 && wt == 2) {
            g.initializers.push_back(payload);
        } else if (fnum == 11 && wt == 2) {
            g.inputs.push_back(ParseValueInfo(payload));
        } else if (fnum == 12 && wt == 2) {
            g.outputs.push_back(ParseValueInfo(payload));
        }
    }
    return g;
}

inline std::string RandomHexSuffix() {
    std::random_device rd;
    std::ostringstream oss;
    oss << std::hex << rd() << rd();
    return oss.str();
}

} // namespace detail

inline std::string Sha256Bytes(const uint8_t* data, size_t size) {
    detail::Sha256 h;
    h.Update(data, size);
    return h.FinalHex();
}

inline std::string Sha256String(const std::string& text) {
    return Sha256Bytes(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

inline std::string Sha256File(const std::filesystem::path& path) {
    const auto bytes = detail::ReadFileBytes(path);
    return Sha256Bytes(bytes.data(), bytes.size());
}

struct SpecializedGraphInfo {
    std::filesystem::path onnx_path;
    std::string source_sha256;
    std::string derived_key;
    int input_width{0};
    int input_height{0};
    int output_width{0};
    int output_height{0};
    int scale{2};
    bool quantized{false};
    bool cache_hit{false};
};

inline SpecializedGraphInfo SpecializeOrLoadNhwcUint8(const std::filesystem::path& source_onnx,
                                                      int target_width, int target_height,
                                                      const std::filesystem::path& cache_dir) {
    if (target_width <= 0 || target_height <= 0) {
        throw std::runtime_error("Target specialization dimensions must be positive");
    }
    const auto bytes = detail::ReadFileBytes(source_onnx);
    const std::string src_hash = Sha256Bytes(bytes.data(), bytes.size());
    const auto model = detail::ParseModel(bytes);
    const auto graph = detail::ParseGraph(model.graph_raw);
    if (graph.inputs.size() != 1 || graph.outputs.size() != 1) {
        throw std::runtime_error("Expected single-input/single-output SR ONNX graph");
    }
    const auto& in = graph.inputs[0];
    const auto& out = graph.outputs[0];
    if (in.dims.size() != 4 || out.dims.size() != 4) {
        throw std::runtime_error("Expected 4D tensor contract in ONNX graph");
    }

    bool already_nhwc_uint8 = false;
    int64_t orig_in_h = 0, orig_in_w = 0, orig_out_h = 0, orig_out_w = 0;
    if (in.elem_type == 2 && out.elem_type == 2 && in.dims[3] == 3 && out.dims[3] == 3) {
        already_nhwc_uint8 = true;
        orig_in_h = in.dims[1];
        orig_in_w = in.dims[2];
        orig_out_h = out.dims[1];
        orig_out_w = out.dims[2];
    } else if (in.elem_type == 1 && out.elem_type == 1 && in.dims[1] == 3 && out.dims[1] == 3) {
        already_nhwc_uint8 = false;
        orig_in_h = in.dims[2];
        orig_in_w = in.dims[3];
        orig_out_h = out.dims[2];
        orig_out_w = out.dims[3];
    } else {
        throw std::runtime_error("Unsupported ONNX I/O layout/dtype (expected RGB NCHW FP32 or NHWC UINT8)");
    }
    if (orig_in_h <= 0 || orig_in_w <= 0 || orig_out_h <= 0 || orig_out_w <= 0) {
        throw std::runtime_error("ONNX model must have positive static spatial dimensions");
    }
    const int scale = static_cast<int>(orig_out_h / orig_in_h);
    if ((scale != 2 && scale != 4) || orig_out_w != orig_in_w * scale) {
        throw std::runtime_error("Unsupported SR scale factor (expected 2x or 4x)");
    }
    bool quantized = false;
    for (const auto& n : graph.nodes) {
        if (n.op_type == "QuantizeLinear") {
            quantized = true;
            break;
        }
    }

    SpecializedGraphInfo info;
    info.source_sha256 = src_hash;
    info.input_width = target_width;
    info.input_height = target_height;
    info.scale = scale;
    info.output_width = target_width * scale;
    info.output_height = target_height * scale;
    info.quantized = quantized;

    if (already_nhwc_uint8 && orig_in_w == target_width && orig_in_h == target_height) {
        info.onnx_path = source_onnx;
        info.derived_key = src_hash;
        info.cache_hit = true;
        return info;
    }

    std::ostringstream key_payload;
    key_payload << "snapryu-qsr-nhwc-u8-v1:" << src_hash << ":" << target_width << "x"
                << target_height << "x3:scale=" << scale << ":q=" << (quantized ? 1 : 0);
    info.derived_key = Sha256String(key_payload.str());

    const auto derived_dir = cache_dir / "derived";
    std::error_code ec;
    std::filesystem::create_directories(derived_dir, ec);
    info.onnx_path = derived_dir / (info.derived_key + ".onnx");
    if (std::filesystem::is_regular_file(info.onnx_path, ec)) {
        info.cache_hit = true;
        return info;
    }

    const std::string orig_in = in.name;
    const std::string orig_out = out.name;
    const std::string inner_in = "__qsr_inner_in_nchw";
    const std::string inner_out = "__qsr_inner_out_nchw";

    // Strip redundant AIMET QAT entry Q->DQ so Hexagon HTP fuses input quantization directly.
    size_t skip_nodes = 0;
    std::string replaced_in_name = orig_in;
    if (quantized && graph.nodes.size() >= 2 && graph.nodes[0].op_type == "QuantizeLinear" &&
        graph.nodes[1].op_type == "DequantizeLinear" && !graph.nodes[0].inputs.empty() &&
        graph.nodes[0].inputs[0] == orig_in && !graph.nodes[0].outputs.empty() &&
        !graph.nodes[1].inputs.empty() && graph.nodes[1].inputs[0] == graph.nodes[0].outputs[0] &&
        !graph.nodes[1].outputs.empty()) {
        skip_nodes = 2;
        replaced_in_name = graph.nodes[1].outputs[0];
    }

    std::vector<uint8_t> new_graph;
    new_graph.reserve(model.graph_raw.size + 4096);

    const auto n_in_dq = detail::MakeSimpleNode(
        "DequantizeLinear", {orig_in, "__qsr_io_scale", "__qsr_io_zp"}, {"__qsr_in_dq"},
        "__qsr_pre_dq");
    const auto n_in_tr = detail::MakeSimpleNode(
        "Transpose", {"__qsr_in_dq"}, {inner_in}, "__qsr_pre_transpose",
        {detail::MakeIntsAttribute("perm", {0, 3, 1, 2})});
    detail::WriteBytesField(new_graph, 1, n_in_dq.data(), n_in_dq.size());
    detail::WriteBytesField(new_graph, 1, n_in_tr.data(), n_in_tr.size());

    for (size_t i = skip_nodes; i < graph.nodes.size(); ++i) {
        const auto rewritten = detail::RewriteNodeIo(graph.nodes[i].raw, replaced_in_name, inner_in,
                                                     orig_out, inner_out);
        detail::WriteBytesField(new_graph, 1, rewritten.data(), rewritten.size());
    }

    std::string post_src = inner_out;
    if (!quantized) {
        const auto n_clip = detail::MakeSimpleNode(
            "Clip", {inner_out, "__qsr_clip_min", "__qsr_clip_max"}, {"__qsr_out_clamped"},
            "__qsr_post_clip");
        detail::WriteBytesField(new_graph, 1, n_clip.data(), n_clip.size());
        post_src = "__qsr_out_clamped";
    }
    const auto n_out_tr = detail::MakeSimpleNode(
        "Transpose", {post_src}, {"__qsr_out_nhwc"}, "__qsr_post_transpose",
        {detail::MakeIntsAttribute("perm", {0, 2, 3, 1})});
    const auto n_out_q = detail::MakeSimpleNode(
        "QuantizeLinear", {"__qsr_out_nhwc", "__qsr_io_scale", "__qsr_io_zp"}, {orig_out},
        "__qsr_post_q");
    detail::WriteBytesField(new_graph, 1, n_out_tr.data(), n_out_tr.size());
    detail::WriteBytesField(new_graph, 1, n_out_q.data(), n_out_q.size());

    const std::string gname = (graph.name.empty() ? "sr_graph" : graph.name) + "_nhwc_" +
                              std::to_string(target_width) + "x" + std::to_string(target_height);
    detail::WriteStringField(new_graph, 2, gname);

    for (const auto& init : graph.initializers) {
        detail::WriteBytesField(new_graph, 5, init.data, init.size);
    }
    const auto t_scale = detail::MakeScalarFloatTensor("__qsr_io_scale", 1.0f / 255.0f);
    const auto t_zp = detail::MakeScalarUint8Tensor("__qsr_io_zp", 0);
    const auto t_cmin = detail::MakeScalarFloatTensor("__qsr_clip_min", 0.0f);
    const auto t_cmax = detail::MakeScalarFloatTensor("__qsr_clip_max", 1.0f);
    detail::WriteBytesField(new_graph, 5, t_scale.data(), t_scale.size());
    detail::WriteBytesField(new_graph, 5, t_zp.data(), t_zp.size());
    detail::WriteBytesField(new_graph, 5, t_cmin.data(), t_cmin.size());
    detail::WriteBytesField(new_graph, 5, t_cmax.data(), t_cmax.size());

    const auto vi_in = detail::MakeValueInfo(orig_in, 2, {1, target_height, target_width, 3});
    const auto vi_out =
        detail::MakeValueInfo(orig_out, 2, {1, info.output_height, info.output_width, 3});
    detail::WriteBytesField(new_graph, 11, vi_in.data(), vi_in.size());
    detail::WriteBytesField(new_graph, 12, vi_out.data(), vi_out.size());

    std::vector<uint8_t> new_model;
    new_model.reserve(new_graph.size() + 256);
    detail::WriteVarintField(new_model, 1, (std::max<uint64_t>)(8, model.ir_version));
    detail::WriteStringField(new_model, 2, "snapryu-quicksr");
    detail::WriteBytesField(new_model, 7, new_graph.data(), new_graph.size());

    uint64_t default_opset = 13;
    std::vector<detail::Span> extra_opsets;
    for (const auto& op : model.opset_imports) {
        std::string domain;
        uint64_t ver = 0;
        size_t opos = 0;
        while (opos < op.size) {
            uint64_t otag = 0;
            if (!detail::ReadVarint(op.data, op.size, opos, otag)) {
                break;
            }
            const uint32_t of = static_cast<uint32_t>(otag >> 3u);
            const uint32_t owt = static_cast<uint32_t>(otag & 7u);
            if (of == 1 && owt == 2) {
                detail::Span p{};
                if (!detail::SkipField(op.data, op.size, opos, owt, p)) {
                    break;
                }
                domain.assign(reinterpret_cast<const char*>(p.data), p.size);
            } else if (of == 2 && owt == 0) {
                if (!detail::ReadVarint(op.data, op.size, opos, ver)) {
                    break;
                }
            } else {
                detail::Span p{};
                if (!detail::SkipField(op.data, op.size, opos, owt, p)) {
                    break;
                }
            }
        }
        if (domain.empty()) {
            default_opset = (std::max)(default_opset, ver);
        } else {
            extra_opsets.push_back(op);
        }
    }
    std::vector<uint8_t> def_op_msg;
    detail::WriteVarintField(def_op_msg, 2, default_opset);
    detail::WriteBytesField(new_model, 8, def_op_msg.data(), def_op_msg.size());
    for (const auto& op : extra_opsets) {
        detail::WriteBytesField(new_model, 8, op.data, op.size);
    }
    for (const auto& md : model.metadata_props) {
        detail::WriteBytesField(new_model, 14, md.data, md.size);
    }

    const auto tmp_path =
        derived_dir / ("." + info.derived_key + "." + detail::RandomHexSuffix() + ".tmp.onnx");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            throw std::runtime_error("Cannot create temp specialized ONNX");
        }
        ofs.write(reinterpret_cast<const char*>(new_model.data()),
                  static_cast<std::streamsize>(new_model.size()));
        ofs.flush();
        if (!ofs.good()) {
            throw std::runtime_error("Failed writing specialized ONNX");
        }
    }
    std::filesystem::rename(tmp_path, info.onnx_path, ec);
    if (ec) {
        std::filesystem::remove(info.onnx_path, ec);
        std::filesystem::rename(tmp_path, info.onnx_path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            throw std::runtime_error("Atomic publish of specialized ONNX failed: " + ec.message());
        }
    }
    info.cache_hit = false;
    return info;
}

} // namespace Vulkan::QuickSrDetail
