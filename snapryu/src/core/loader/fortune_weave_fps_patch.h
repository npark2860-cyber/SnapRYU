// SPDX-FileCopyrightText: Copyright 2026 SnapRYU Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Loader {

inline constexpr uint64_t FortuneWeaveProgramId = 0x04007EF01F8AE000ULL;

enum class FortuneWeavePatchStatus {
    Disabled,
    NotFound,
    Ambiguous,
    NoStubRoom,
    PatchedTrampoline,
    PatchedInPlace,
};

struct FortuneWeavePatchResult {
    FortuneWeavePatchStatus status{FortuneWeavePatchStatus::NotFound};
    uint64_t global_offset{0};
    uint32_t field_offset{0};
    size_t reader_count{0};
    size_t patched_sites{0};
    uint64_t stub_offset{0};
};

namespace Detail {

inline constexpr size_t MinTargetReaders = 8;
inline constexpr uint32_t FloatSixtyBits = 0x42700000U; // 60.0f
inline constexpr uint32_t AdrpMask = 0x9F000000U;
inline constexpr uint32_t AdrpOp = 0x90000000U;
inline constexpr uint32_t MovzWMask = 0xFF800000U;
inline constexpr uint32_t MovzWOp = 0x52800000U;
inline constexpr uint32_t AddImm64Mask = 0xFFC00000U;
inline constexpr uint32_t AddImm64Op = 0x91000000U;
inline constexpr uint32_t Ldr64Mask = 0xFFC00000U;
inline constexpr uint32_t Ldr64Op = 0xF9400000U;
inline constexpr uint32_t LdrSMask = 0xFFC00000U;
inline constexpr uint32_t LdrSOp = 0xBD400000U;
inline constexpr uint32_t StrWMask = 0xFFC00000U;
inline constexpr uint32_t StrWOp = 0xB9000000U;
inline constexpr uint32_t ScvtfMask = 0xFFFFFFE0U;
inline constexpr uint32_t ScvtfOp = 0x5E21D800U;
inline constexpr uint32_t FdivSMask = 0xFFE0FC00U;
inline constexpr uint32_t FdivSOp = 0x1E201800U;
inline constexpr uint32_t FmovSWMask = 0xFFFFFC1FU;
inline constexpr uint32_t FmovSWOp = 0x1E270000U;
inline constexpr uint32_t PushXSpPre16 = 0xF81F0FE0U; // str xRt, [sp, #-16]!
inline constexpr uint32_t PopXSpPost16 = 0xF84107E0U; // ldr xRt, [sp], #16
inline constexpr uint32_t BranchOp = 0x14000000U;
inline constexpr uint32_t RetInsn = 0xD65F03C0U;

struct FpsStoreSite {
    uint64_t pc{0};
    uint64_t mov_pc{0};
    uint32_t k_reg{0};
    uint32_t b_reg{0};
    uint32_t field_off{0};
    uint32_t imm_val{0};
};

struct PairHash {
    size_t operator()(const std::pair<uint64_t, uint32_t>& p) const noexcept {
        return std::hash<uint64_t>{}(p.first ^ (static_cast<uint64_t>(p.second) * 0x9E3779B97F4A7C15ULL));
    }
};

inline bool FitsRange(size_t total, uint64_t offset, uint64_t size) noexcept {
    return total >= size && offset <= total - size;
}

template <typename T>
inline T ReadLe(std::span<const uint8_t> buf, uint64_t offset) noexcept {
    T val{};
    std::memcpy(&val, buf.data() + offset, sizeof(T));
    return val;
}

inline void WriteU32(std::span<uint8_t> buf, uint64_t offset, uint32_t val) noexcept {
    std::memcpy(buf.data() + offset, &val, sizeof(val));
}

inline uint64_t DecodeAdrpPage(uint32_t insn, uint64_t pc) noexcept {
    int64_t imm = static_cast<int64_t>((((insn >> 5) & 0x7FFFFU) << 2) | ((insn >> 29) & 3U)) << 12;
    if ((imm & (int64_t{1} << 32)) != 0) {
        imm -= (int64_t{1} << 33);
    }
    return static_cast<uint64_t>(static_cast<int64_t>(pc & ~uint64_t{0xFFF}) + imm);
}

inline bool DecodeMovzW(uint32_t insn, uint32_t& rd_out, uint32_t& val_out) noexcept {
    if ((insn & MovzWMask) != MovzWOp) {
        return false;
    }
    rd_out = insn & 31U;
    val_out = ((insn >> 5) & 0xFFFFU) << (16U * ((insn >> 21) & 1U));
    return true;
}

inline bool IsControlFlow(uint32_t u) noexcept {
    if ((u & 0x7C000000U) == 0x14000000U) {
        return true;
    }
    if ((u & 0x7E000000U) == 0x34000000U || (u & 0x7E000000U) == 0x36000000U) {
        return true;
    }
    if ((u & 0xFF000000U) == 0x54000000U || (u & 0xFF000000U) == 0xD4000000U) {
        return true;
    }
    return (u & 0xFE000000U) == 0xD6000000U;
}

inline bool ClobbersGpr(uint32_t u, uint32_t reg) noexcept {
    if (reg >= 31U) {
        return false;
    }
    if ((u & 0xFC000000U) == 0x94000000U || (u & 0xFFFFFC1FU) == 0xD63F0000U) {
        return reg <= 18U || reg == 30U;
    }
    if ((u & 0xFFF00000U) == 0xD5300000U) {
        return (u & 31U) == reg;
    }
    if ((u & 0x1C000000U) == 0x14000000U) {
        return false;
    }
    if ((u & 0x0A000000U) == 0x08000000U) {
        const bool is_simd = ((u >> 26) & 1U) != 0;
        if ((u & 0x3A000000U) == 0x28000000U) {
            const uint32_t mode = (u >> 23) & 3U;
            if ((mode == 1U || mode == 3U) && ((u >> 5) & 31U) == reg) {
                return true;
            }
            if (!is_simd && ((u >> 22) & 1U) != 0) {
                return (u & 31U) == reg || ((u >> 10) & 31U) == reg;
            }
            return false;
        }
        if ((u & 0x3B000000U) == 0x18000000U) {
            return !is_simd && (u & 31U) == reg;
        }
        if ((u & 0x3F000000U) == 0x08000000U || (u & 0x3B200C00U) == 0x38200000U) {
            return (u & 31U) == reg || ((u >> 16) & 31U) == reg || ((u >> 10) & 31U) == reg;
        }
        if ((u & 0x3B000000U) == 0x38000000U && ((u >> 21) & 1U) == 0 && ((u >> 10) & 1U) != 0) {
            if (((u >> 5) & 31U) == reg) {
                return true;
            }
        }
        const bool is_load = ((u >> 22) & 3U) != 0;
        return !is_simd && is_load && (u & 31U) == reg;
    }
    if ((u & 0x0E000000U) == 0x0E000000U) {
        if ((u & 0x5F00FC00U) == 0x1E000000U) {
            const uint32_t rmode = (u >> 19) & 3U;
            const uint32_t opcode = (u >> 16) & 7U;
            const bool gpr_to_fp = (rmode == 0U && (opcode == 2U || opcode == 3U || opcode == 7U)) ||
                                   (rmode == 1U && opcode == 7U);
            return !gpr_to_fp && (u & 31U) == reg;
        }
        if ((u & 0xBFE0EC00U) == 0x0E002C00U) {
            return (u & 31U) == reg;
        }
        return false;
    }
    return (u & 31U) == reg;
}

inline bool InBranchRange(uint64_t from, uint64_t to) noexcept {
    const int64_t diff = static_cast<int64_t>(to) - static_cast<int64_t>(from);
    if ((diff & 3) != 0) {
        return false;
    }
    const int64_t words = diff >> 2;
    return words >= -(int64_t{1} << 25) && words < (int64_t{1} << 25);
}

inline uint32_t EncodeBranch(uint64_t from, uint64_t to) noexcept {
    const int64_t words = (static_cast<int64_t>(to) - static_cast<int64_t>(from)) >> 2;
    return BranchOp | (static_cast<uint32_t>(words) & 0x03FFFFFFU);
}

inline std::unordered_map<uint64_t, uint64_t> ParseMod0GotValues(std::span<const uint8_t> image) {
    std::unordered_map<uint64_t, uint64_t> out;
    if (!FitsRange(image.size(), 4, 4)) {
        return out;
    }
    const uint32_t mod0 = ReadLe<uint32_t>(image, 4);
    if (!FitsRange(image.size(), mod0, 8) || std::memcmp(image.data() + mod0, "MOD0", 4) != 0) {
        return out;
    }
    const int32_t dyn_rel = ReadLe<int32_t>(image, mod0 + 4);
    const int64_t dyn_signed = static_cast<int64_t>(mod0) + dyn_rel;
    if (dyn_signed < 0) {
        return out;
    }
    const uint64_t dyn = static_cast<uint64_t>(dyn_signed);
    std::unordered_map<int64_t, uint64_t> tags;
    for (uint64_t k = 0; k < 4096 && FitsRange(image.size(), dyn + k * 16, 16); ++k) {
        const int64_t tag = ReadLe<int64_t>(image, dyn + k * 16);
        const uint64_t val = ReadLe<uint64_t>(image, dyn + k * 16 + 8);
        if (tag == 0) {
            break;
        }
        tags.try_emplace(tag, val);
    }

    if (const auto rela_sz_it = tags.find(8), rela_it = tags.find(7);
        rela_sz_it != tags.end() && rela_it != tags.end()) {
        const uint64_t n_rela = std::min<uint64_t>(rela_sz_it->second / 24, image.size() / 24);
        const auto symtab_it = tags.find(6);
        for (uint64_t k = 0; k < n_rela && FitsRange(image.size(), rela_it->second + k * 24, 24); ++k) {
            const uint64_t entry = rela_it->second + k * 24;
            const uint64_t off = ReadLe<uint64_t>(image, entry);
            const uint64_t info = ReadLe<uint64_t>(image, entry + 8);
            const int64_t add = ReadLe<int64_t>(image, entry + 16);
            const uint32_t rtype = static_cast<uint32_t>(info);
            if (rtype == 1027U) {
                out[off] = static_cast<uint64_t>(add);
            } else if ((rtype == 257U || rtype == 1025U) && symtab_it != tags.end()) {
                const uint64_t sym_off = symtab_it->second + (info >> 32) * 24;
                if (FitsRange(image.size(), sym_off, 24)) {
                    const uint16_t shndx = ReadLe<uint16_t>(image, sym_off + 6);
                    const uint64_t sym_val = ReadLe<uint64_t>(image, sym_off + 8);
                    if (shndx != 0) {
                        out[off] = static_cast<uint64_t>(static_cast<int64_t>(sym_val) + add);
                    }
                }
            }
        }
    }

    if (const auto relr_sz_it = tags.find(35), relr_it = tags.find(36);
        relr_sz_it != tags.end() && relr_it != tags.end()) {
        const uint64_t n_relr = std::min<uint64_t>(relr_sz_it->second / 8, image.size() / 8);
        uint64_t where = 0;
        for (uint64_t k = 0; k < n_relr && FitsRange(image.size(), relr_it->second + k * 8, 8); ++k) {
            const uint64_t e = ReadLe<uint64_t>(image, relr_it->second + k * 8);
            if ((e & 1ULL) == 0) {
                where = e;
                if (FitsRange(image.size(), where, 8)) {
                    out[where] = ReadLe<uint64_t>(image, where);
                }
                where += 8;
            } else {
                for (uint64_t bit = 0; bit < 63; ++bit) {
                    if (((e >> (bit + 1)) & 1ULL) != 0) {
                        const uint64_t addr = where + bit * 8;
                        if (FitsRange(image.size(), addr, 8)) {
                            out[addr] = ReadLe<uint64_t>(image, addr);
                        }
                    }
                }
                where += 63 * 8;
            }
        }
    }
    return out;
}

class GlobalResolver {
public:
    GlobalResolver(std::span<const uint8_t> img, uint64_t text_beg)
        : image_{img}, text_beg_{text_beg} {}

    std::optional<uint64_t> Resolve(uint64_t pc, uint32_t b_reg) {
        for (uint64_t step = 4; step < 40 && pc >= text_beg_ + step; step += 4) {
            const uint64_t k = pc - step;
            const uint32_t u = ReadLe<uint32_t>(image_, k);
            if (IsControlFlow(u)) {
                return std::nullopt;
            }
            if ((u & 31U) == b_reg && (u & Ldr64Mask) == Ldr64Op) {
                if (((u >> 10) & 0xFFFU) != 0) {
                    return std::nullopt;
                }
                return ResolveAddressReg(k, (u >> 5) & 31U);
            }
            if (ClobbersGpr(u, b_reg)) {
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

private:
    std::optional<uint64_t> FindPage(uint64_t pc, uint32_t a_reg) const {
        for (uint64_t step = 4; step < 24 && pc >= text_beg_ + step; step += 4) {
            const uint64_t k = pc - step;
            const uint32_t u = ReadLe<uint32_t>(image_, k);
            if (IsControlFlow(u)) {
                return std::nullopt;
            }
            if ((u & AdrpMask) == AdrpOp && (u & 31U) == a_reg) {
                return DecodeAdrpPage(u, k);
            }
            if (ClobbersGpr(u, a_reg)) {
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    std::optional<uint64_t> ResolveAddressReg(uint64_t ldr_pc, uint32_t a_reg) {
        for (uint64_t step = 4; step < 32 && ldr_pc >= text_beg_ + step; step += 4) {
            const uint64_t k2 = ldr_pc - step;
            const uint32_t v = ReadLe<uint32_t>(image_, k2);
            if (IsControlFlow(v)) {
                return std::nullopt;
            }
            if ((v & 31U) != a_reg) {
                if (ClobbersGpr(v, a_reg)) {
                    return std::nullopt;
                }
                continue;
            }
            if ((v & AddImm64Mask) == AddImm64Op && ((v >> 5) & 31U) == a_reg) {
                const auto page = FindPage(k2, a_reg);
                return page ? std::optional<uint64_t>(*page + ((v >> 10) & 0xFFFU)) : std::nullopt;
            }
            if ((v & Ldr64Mask) == Ldr64Op && ((v >> 5) & 31U) == a_reg) {
                const auto page = FindPage(k2, a_reg);
                if (!page) {
                    return std::nullopt;
                }
                if (!got_loaded_) {
                    got_ = ParseMod0GotValues(image_);
                    got_loaded_ = true;
                }
                const uint64_t slot = *page + static_cast<uint64_t>((v >> 10) & 0xFFFU) * 8ULL;
                const auto it = got_.find(slot);
                return it != got_.end() ? std::optional<uint64_t>(it->second) : std::nullopt;
            }
            return std::nullopt;
        }
        return std::nullopt;
    }

    std::span<const uint8_t> image_;
    uint64_t text_beg_{0};
    bool got_loaded_{false};
    std::unordered_map<uint64_t, uint64_t> got_;
};

inline bool MatchSixtyDivReader(std::span<const uint8_t> image, uint64_t pc, uint64_t text_beg,
                                uint64_t text_end, uint32_t s_reg) noexcept {
    uint64_t conv = 0;
    const uint64_t conv_lim = std::min<uint64_t>(text_end, pc + 24);
    for (uint64_t k = pc + 4; k + 4 <= conv_lim; k += 4) {
        const uint32_t w = ReadLe<uint32_t>(image, k);
        if (IsControlFlow(w)) {
            break;
        }
        if ((w & ScvtfMask) == (ScvtfOp | (s_reg << 5))) {
            conv = k;
            break;
        }
    }
    if (conv == 0) {
        return false;
    }
    const uint32_t c_reg = ReadLe<uint32_t>(image, conv) & 31U;
    uint64_t div_pc = 0;
    const uint64_t div_lim = std::min<uint64_t>(text_end, conv + 20);
    for (uint64_t k = conv + 4; k + 4 <= div_lim; k += 4) {
        const uint32_t w = ReadLe<uint32_t>(image, k);
        if (IsControlFlow(w)) {
            break;
        }
        if ((w & FdivSMask) == FdivSOp && ((w >> 16) & 31U) == c_reg) {
            div_pc = k;
            break;
        }
    }
    if (div_pc == 0) {
        return false;
    }
    const uint32_t m_reg = (ReadLe<uint32_t>(image, div_pc) >> 5) & 31U;
    uint64_t fm_pc = 0;
    for (uint64_t step = 4; step < 48 && div_pc >= text_beg + step; step += 4) {
        const uint64_t k = div_pc - step;
        const uint32_t w = ReadLe<uint32_t>(image, k);
        if (IsControlFlow(w)) {
            break;
        }
        if ((w & FmovSWMask) == (FmovSWOp | m_reg)) {
            fm_pc = k;
            break;
        }
    }
    if (fm_pc == 0) {
        return false;
    }
    const uint32_t w_sixty = (ReadLe<uint32_t>(image, fm_pc) >> 5) & 31U;
    for (uint64_t step = 4; step < 32 && fm_pc >= text_beg + step; step += 4) {
        const uint32_t w = ReadLe<uint32_t>(image, fm_pc - step);
        if (IsControlFlow(w)) {
            break;
        }
        uint32_t rd = 0, val = 0;
        if (DecodeMovzW(w, rd, val) && rd == w_sixty) {
            return val == FloatSixtyBits;
        }
        if (ClobbersGpr(w, w_sixty)) {
            break;
        }
    }
    return false;
}

inline bool CanPatchMovzInPlace(std::span<const uint8_t> image, const FpsStoreSite& s,
                                uint64_t text_end) noexcept {
    return s.mov_pc + 4 == s.pc && s.pc + 8 <= text_end &&
           ReadLe<uint32_t>(image, s.pc + 4) == RetInsn &&
           s.k_reg >= 8U && s.k_reg <= 17U && s.k_reg != s.b_reg;
}

} // namespace Detail

inline FortuneWeavePatchResult ApplyFortuneWeave60FpsPatch(std::span<uint8_t> image, uint64_t text_beg,
                                                           uint64_t text_size, uint64_t stub_limit,
                                                           uint64_t data_off, bool enabled) {
    FortuneWeavePatchResult res{};
    if ((text_beg & 3ULL) != 0 || (text_size & 3ULL) != 0 || text_size < 16 ||
        !Detail::FitsRange(image.size(), text_beg, text_size)) {
        return res;
    }
    const uint64_t text_end = text_beg + text_size;

    const std::span<const uint8_t> cimg{image.data(), image.size()};
    Detail::GlobalResolver resolver{cimg, text_beg};
    std::unordered_map<std::pair<uint64_t, uint32_t>, size_t, Detail::PairHash> readers;
    std::unordered_map<std::pair<uint64_t, uint32_t>, std::vector<Detail::FpsStoreSite>, Detail::PairHash> stores;

    for (uint64_t pc = text_beg; pc + 4 <= text_end; pc += 4) {
        const uint32_t u = Detail::ReadLe<uint32_t>(cimg, pc);
        if ((u & Detail::LdrSMask) == Detail::LdrSOp) {
            const uint32_t t_reg = u & 31U;
            const uint32_t b_reg = (u >> 5) & 31U;
            const uint32_t f_off = ((u >> 10) & 0xFFFU) * 4U;
            if (!Detail::MatchSixtyDivReader(cimg, pc, text_beg, text_end, t_reg)) {
                continue;
            }
            const auto g = resolver.Resolve(pc, b_reg);
            if (g && *g >= data_off) {
                ++readers[{*g, f_off}];
            }
        } else if ((u & Detail::StrWMask) == Detail::StrWOp) {
            const uint32_t k_reg = u & 31U;
            const uint32_t b_reg = (u >> 5) & 31U;
            const uint32_t f_off = ((u >> 10) & 0xFFFU) * 4U;
            uint32_t found_val = 0;
            uint64_t mov_pc = 0;
            for (uint64_t step = 4; step < 32 && pc >= text_beg + step; step += 4) {
                const uint32_t w = Detail::ReadLe<uint32_t>(cimg, pc - step);
                if (Detail::IsControlFlow(w)) {
                    break;
                }
                uint32_t rd = 0, val = 0;
                if (Detail::DecodeMovzW(w, rd, val) && rd == k_reg) {
                    found_val = val;
                    mov_pc = pc - step;
                    break;
                }
                if (Detail::ClobbersGpr(w, k_reg)) {
                    break;
                }
            }
            if (found_val != 30U && found_val != 60U) {
                continue;
            }
            const auto g = resolver.Resolve(pc, b_reg);
            if (g && *g >= data_off) {
                stores[{*g, f_off}].push_back({pc, mov_pc, k_reg, b_reg, f_off, found_val});
            }
        }
    }

    std::vector<std::pair<uint64_t, uint32_t>> qualified;
    for (const auto& [key, rcount] : readers) {
        if (rcount < Detail::MinTargetReaders) {
            continue;
        }
        const auto st_it = stores.find(key);
        if (st_it == stores.end()) {
            continue;
        }
        const bool has_30 = std::any_of(st_it->second.begin(), st_it->second.end(),
                                        [](const Detail::FpsStoreSite& s) { return s.imm_val == 30U; });
        if (has_30) {
            qualified.push_back(key);
        }
    }

    if (qualified.empty()) {
        res.status = FortuneWeavePatchStatus::NotFound;
        return res;
    }
    if (qualified.size() > 1) {
        res.status = FortuneWeavePatchStatus::Ambiguous;
        return res;
    }

    const auto target = qualified.front();
    res.global_offset = target.first;
    res.field_offset = target.second;
    res.reader_count = readers[target];

    std::vector<Detail::FpsStoreSite> sites_30;
    for (const auto& s : stores[target]) {
        if (s.imm_val == 30U) {
            sites_30.push_back(s);
        }
    }

    if (!enabled) {
        res.status = FortuneWeavePatchStatus::Disabled;
        res.patched_sites = sites_30.size();
        return res;
    }

    const uint64_t stub_beg = (text_end + 3ULL) & ~uint64_t{3};
    const uint64_t stub_bytes = 20ULL * sites_30.size();
    bool can_trampoline = stub_beg + stub_bytes <= stub_limit &&
                          Detail::FitsRange(image.size(), stub_beg, stub_bytes);
    for (uint64_t o = stub_beg; can_trampoline && o < stub_beg + stub_bytes; o += 4) {
        can_trampoline = Detail::ReadLe<uint32_t>(cimg, o) == 0U;
    }
    for (size_t idx = 0; can_trampoline && idx < sites_30.size(); ++idx) {
        const auto& site = sites_30[idx];
        const uint64_t s_at = stub_beg + idx * 20ULL;
        can_trampoline = site.b_reg < 31U && site.b_reg != 18U &&
                         Detail::InBranchRange(site.pc, s_at) &&
                         Detail::InBranchRange(s_at + 16ULL, site.pc + 4ULL);
    }

    if (can_trampoline) {
        for (size_t idx = 0; idx < sites_30.size(); ++idx) {
            const auto& site = sites_30[idx];
            const uint64_t s_at = stub_beg + idx * 20ULL;
            const uint32_t sc = (site.b_reg == 16U) ? 17U : 16U;
            const uint32_t orig = Detail::ReadLe<uint32_t>(cimg, site.pc);
            Detail::WriteU32(image, s_at + 0, Detail::PushXSpPre16 | sc);
            Detail::WriteU32(image, s_at + 4, Detail::MovzWOp | (60U << 5) | sc);
            Detail::WriteU32(image, s_at + 8, (orig & ~0x1FU) | sc);
            Detail::WriteU32(image, s_at + 12, Detail::PopXSpPost16 | sc);
            Detail::WriteU32(image, s_at + 16, Detail::EncodeBranch(s_at + 16, site.pc + 4));
            Detail::WriteU32(image, site.pc, Detail::EncodeBranch(site.pc, s_at));
        }
        res.status = FortuneWeavePatchStatus::PatchedTrampoline;
        res.patched_sites = sites_30.size();
        res.stub_offset = stub_beg;
        return res;
    }

    const bool can_inplace = std::all_of(sites_30.begin(), sites_30.end(), [&](const Detail::FpsStoreSite& s) {
        return Detail::CanPatchMovzInPlace(cimg, s, text_end);
    });
    if (can_inplace) {
        for (const auto& site : sites_30) {
            Detail::WriteU32(image, site.mov_pc, Detail::MovzWOp | (60U << 5) | site.k_reg);
        }
        res.status = FortuneWeavePatchStatus::PatchedInPlace;
        res.patched_sites = sites_30.size();
        return res;
    }

    res.status = FortuneWeavePatchStatus::NoStubRoom;
    return res;
}

} // namespace Loader
