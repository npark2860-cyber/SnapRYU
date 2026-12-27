// SPDX-License-Identifier: GPL-3.0-or-later
// Use the gfx_vk_exec.c target flags plus -UNDEBUG. Run once for each
// SNAPRYU_OOT_ATOMIC=0,1,2. No Vulkan device, DLL, driver or game is needed.
#include "../gfx_vk.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#undef VKLOG
#define VKLOG(...) ((void)0)
#ifndef DMSH_GMEM_MAP_ENTRIES
#define DMSH_GMEM_MAP_ENTRIES 4096
#endif
#ifndef DMSH_GMEM_MAP_ENTRY
#define DMSH_GMEM_MAP_ENTRY 32
#endif
#include "../oot_atomic_map.h"

typedef union {
    VkDescriptorBufferInfo buffer;
    struct { VkDeviceAddress address; VkDeviceSize range; VkFormat format; } addr;
} eden_entry;
enum { BDA = 0x80000, BASE = 0x100000, ALIAS = 0x200000, GPU = 0x300000 };
static uint8_t guest[8192], scratch[16384];
static const VkBuffer original = (VkBuffer)1, arena = (VkBuffer)2;
static const VkBuffer original_table = (VkBuffer)7, staged_table = (VkBuffer)8;
typedef struct { uint64_t lo, hi, delta, pad; } map_entry;
_Static_assert(sizeof(map_entry) == DMSH_GMEM_MAP_ENTRY, "wrong pool map ABI");
static map_entry base_map[DMSH_GMEM_MAP_ENTRIES], output_map[DMSH_GMEM_MAP_ENTRIES];
static uint32_t base_count;
static const VkCommandBuffer cmd = (VkCommandBuffer)3, other = (VkCommandBuffer)4;
static vkpool_t pool = {.lo=BASE, .hi=BASE+sizeof guest, .buf=(VkBuffer)1, .zero_copy=1};
static int active, alloc_fail, no_bda, g_dispatch_ind, rewinds, releases;
static uint64_t g_dispatch_indaddr;
static VkDeviceSize used;
static VkDescriptorBufferInfo bound[3];
static int copies, merges, objects, timing, copy_phase, merging;
vkdev_t V;
_Thread_local void (*vk_oot_stage_flush)(VkCommandBuffer);

int nvnh_oot_gpu_active(void) { return active; }
int vk_pool_has(uint64_t a, uint64_t n) {
    return a >= BASE && a <= BASE+sizeof guest && n <= BASE+sizeof guest-a;
}
uint64_t nvn_vpool_phys(uint64_t a, uint64_t *avail) {
    if (a < ALIAS || a >= ALIAS+sizeof guest) return 0;
    *avail = ALIAS+sizeof guest-a;
    return BASE+(a-ALIAS);
}
const uint8_t *vk_oot_gmem_base(VkBuffer buf, uint32_t *count) {
    if (buf != original_table || !base_count) return NULL;
    *count = base_count;
    return (const uint8_t *)base_map;
}
void *vk_scratch(VkDeviceSize n, VkDeviceSize align, VkBuffer *buf, VkDeviceSize *off) {
    assert(active && n == sizeof output_map && align);
    *buf = staged_table;
    *off = 0;
    return output_map;
}
static VkDeviceAddress eden_bda(VkBuffer b) {
    if (b == original) return BDA;
    if (b == staged_table) return GPU+0x100000;
    return b == arena && !no_bda ? GPU : 0;
}
static void eden_addr_of(eden_entry *e, const VkDescriptorBufferInfo *bi, VkFormat format) {
    assert(eden_bda(bi->buffer) && format == VK_FORMAT_UNDEFINED);
    e->addr.address = eden_bda(bi->buffer) + bi->offset;
    e->addr.range = bi->range;
}
void vk_hy3_rewind(void) { assert(active && !timing); ++rewinds; used = 0; }
void vk_hy3_release_idle(void) { assert(!timing); ++releases; used = 0; }
VkBuffer vk_hy3_mem(VkDeviceSize n, VkDeviceSize align, VkDeviceSize *off) {
    assert(active && n && align == 16);
    VkDeviceSize start = (used + align-1) & ~(align-1);
    if (alloc_fail || start > sizeof scratch || n > sizeof scratch-start) return VK_NULL_HANDLE;
    *off = start;
    used = start+n;
    return arena;
}
void vk_pass_ts(int end, uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws) {
    assert(!w && !h && !draws && end == timing && !vk_oot_stage_flush);
    if (end) {
        assert((fmt == 0x4f4f5401u && copy_phase == 3) ||
               (fmt == 0x4f4f5402u && merging == 2));
        copy_phase = merging = 0;
    }
    timing = !end;
}
void vk_dsl_register(VkDescriptorSetLayout d, const VkDescriptorSetLayoutBinding *b, uint32_t n) {
    assert(d && n == 3 && b[2].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
}
VkDescriptorSet vk_alloc_set(VkDescriptorSetLayout d) {
    assert(d && merging == 1);
    return (VkDescriptorSet)5;
}

// Mock just the pipeline objects and commands consumed by the production header.
#define MOCK_OBJECT(name, type, info) \
    static VkResult VKAPI_CALL create_##name(VkDevice d, const info *ci, const VkAllocationCallbacks *a, type *out) { \
        assert(active && ci && !a); *out = (type)(uintptr_t)(10 + ++objects); return VK_SUCCESS; \
    } \
    static void VKAPI_CALL destroy_##name(VkDevice d, type obj, const VkAllocationCallbacks *a) { \
        assert(obj && !a && objects); --objects; \
    } \
    PFN_vkCreate##name vkCreate##name = create_##name; \
    PFN_vkDestroy##name vkDestroy##name = destroy_##name
MOCK_OBJECT(DescriptorSetLayout, VkDescriptorSetLayout, VkDescriptorSetLayoutCreateInfo);
MOCK_OBJECT(PipelineLayout, VkPipelineLayout, VkPipelineLayoutCreateInfo);
MOCK_OBJECT(ShaderModule, VkShaderModule, VkShaderModuleCreateInfo);
static VkResult VKAPI_CALL create_pipe(VkDevice d, VkPipelineCache cache, uint32_t n,
        const VkComputePipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *out) {
    assert(n == 1 && ci->layout && ci->stage.module && !strcmp(ci->stage.pName, "main"));
    ++objects;
    *out = (VkPipeline)6;
    return VK_SUCCESS;
}
static void VKAPI_CALL destroy_pipe(VkDevice d, VkPipeline p, const VkAllocationCallbacks *a) {
    assert(p == (VkPipeline)6 && objects);
    --objects;
}
static void VKAPI_CALL barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
        VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier *m, uint32_t nb,
        const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    assert(cb == cmd && timing && src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    assert(n == 1 && !nb && !ni && m->srcAccessMask == VK_ACCESS_MEMORY_WRITE_BIT);
    if (dst == VK_PIPELINE_STAGE_TRANSFER_BIT) {
        assert(m->dstAccessMask & VK_ACCESS_TRANSFER_READ_BIT);
        if (!copy_phase) assert(m->dstAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT);
        ++copy_phase;
    } else if (dst == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        assert(m->dstAccessMask & VK_ACCESS_SHADER_READ_BIT);
        merging = 1;
    } else if (dst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) {
        assert(merging == 1 && (m->dstAccessMask & VK_ACCESS_MEMORY_READ_BIT));
        merging = 2;
    } else {
        assert(copy_phase == 2 && (dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
        assert(m->dstAccessMask & VK_ACCESS_SHADER_WRITE_BIT);
        copy_phase = 3;
    }
}
static void VKAPI_CALL copy_buffer(VkCommandBuffer cb, VkBuffer src, VkBuffer dst,
        uint32_t n, const VkBufferCopy *r) {
    assert(cb == cmd && timing && dst == arena && n == 1 && r->dstOffset+r->size <= used);
    if (src == original) {
        assert(copy_phase == 1 && r->srcOffset+r->size <= sizeof guest);
    } else {
        assert(src == arena && copy_phase == 2 && r->srcOffset+r->size <= r->dstOffset);
    }
    memcpy(scratch+r->dstOffset, (src == arena ? scratch : guest)+r->srcOffset, r->size);
    ++copies;
}
static void VKAPI_CALL bind_pipe(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline p) {
    assert(cb == cmd && point == VK_PIPELINE_BIND_POINT_COMPUTE && p == (VkPipeline)6 && merging == 1);
}
static void VKAPI_CALL update_sets(VkDevice d, uint32_t n, const VkWriteDescriptorSet *wr,
        uint32_t count, const VkCopyDescriptorSet *cp) {
    assert(n == 3 && !count);
    for (unsigned i = 0; i < n; ++i) {
        assert(wr[i].dstBinding == i && wr[i].descriptorCount == 1);
        bound[i] = *wr[i].pBufferInfo;
        assert(bound[i].range == bound[0].range && !(bound[i].offset % 16));
        assert(bound[i].buffer == (i == 2 ? original : arena));
        assert(bound[i].offset+bound[i].range <= (i == 2 ? sizeof guest : used));
    }
}
static void VKAPI_CALL bind_sets(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout l,
        uint32_t first, uint32_t n, const VkDescriptorSet *sets, uint32_t nd, const uint32_t *dyn) {
    assert(cb == cmd && point == VK_PIPELINE_BIND_POINT_COMPUTE && !first && n == 1 && *sets && !nd);
}
static void VKAPI_CALL dispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    // Independent byte-level model of vkgen/oot_merge.comp. The test checks the
    // ranges and commands, it does not execute the SPIR-V on a physical GPU.
    assert(cb == cmd && timing && merging == 1 && x == (bound[2].range+1023)/1024 && y == 1 && z == 1);
    for (size_t i = 0; i < bound[2].range; ++i) {
        uint8_t value = scratch[bound[0].offset+i];
        if (value != scratch[bound[1].offset+i]) guest[bound[2].offset+i] = value;
    }
    ++merges;
}
PFN_vkCreateComputePipelines vkCreateComputePipelines = create_pipe;
PFN_vkDestroyPipeline vkDestroyPipeline = destroy_pipe;
PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = barrier;
PFN_vkCmdCopyBuffer vkCmdCopyBuffer = copy_buffer;
PFN_vkCmdBindPipeline vkCmdBindPipeline = bind_pipe;
PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = update_sets;
PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = bind_sets;
PFN_vkCmdDispatch vkCmdDispatch = dispatch;
#include "../oot_atomic.h"

static void setup_map(void) {
    base_count = 5;
    memset(base_map, 0, sizeof base_map);
    for (unsigned i = 1; i < DMSH_GMEM_MAP_ENTRIES; ++i) {
        base_map[i].lo = UINT64_MAX;
        base_map[i].pad = UINT64_C(0x123400001234); // R3 directory must not survive a split
    }
    base_map[0].pad = 32768;
    // The physical address can precede the guest address. Unsigned deltas wrap.
    base_map[1] = (map_entry){BASE, BASE+256, (uint64_t)BDA-BASE, 32768};
    base_map[2] = (map_entry){ALIAS, ALIAS+256, (uint64_t)BDA-ALIAS, 32768};
    base_map[3] = (map_entry){ALIAS+512, ALIAS+544, (uint64_t)BDA+48-(ALIAS+512), 32768};
    base_map[4] = (map_entry){ALIAS+768, ALIAS+800, (uint64_t)BDA+1024-(ALIAS+768), 32768};
}
// Match the shader's search, including the zero entry and the sentinel tail.
static uint64_t address_at(uint64_t guest_address) {
    unsigned index = 0;
    for (unsigned step = DMSH_GMEM_MAP_ENTRIES/2; step; step >>= 1)
        if (output_map[index+step].lo <= guest_address) index += step;
    return guest_address < output_map[index].hi ? guest_address+output_map[index].delta : 0;
}
static void test_remap(void) {
    setup_map();
    static map_entry saved[DMSH_GMEM_MAP_ENTRIES];
    memcpy(saved, base_map, sizeof saved);
    memset(output_map, 0xa5, sizeof output_map);
    const uint8_t *src = (const uint8_t *)base_map;
    uint8_t *out = (uint8_t *)output_map;
    const oot_bda_move moves[] = {{BDA+128, BDA+144, GPU+512}, {BDA+32, BDA+64, GPU}};
    assert(oot_remap_table(src, base_count, moves, 2, out));
    assert(!memcmp(base_map, saved, sizeof saved));
    for (unsigned i = 0; i < DMSH_GMEM_MAP_ENTRIES; ++i) {
        assert(!output_map[i].pad);
        if (i) assert(output_map[i-1].lo <= output_map[i].lo);
    }
    for (unsigned i = 0; i < 256; ++i) {
        uint64_t expect = i >= 32 && i < 64 ? GPU+i-32 :
                          i >= 128 && i < 144 ? GPU+512+i-128 : BDA+i;
        assert(address_at(BASE+i) == expect && address_at(ALIAS+i) == expect);
    }
    assert(address_at(ALIAS+512) == GPU+16 && address_at(ALIAS+527) == GPU+31);
    assert(address_at(ALIAS+528) == BDA+64 && address_at(ALIAS+543) == BDA+79);
    assert(address_at(ALIAS+768) == BDA+1024 && address_at(ALIAS+799) == BDA+1055);
    assert(!address_at(0) && !address_at(BASE-1) && !address_at(BASE+256));
    assert(!address_at(ALIAS+511) && !address_at(ALIAS+544) && !address_at(ALIAS+800));
    const oot_bda_move overlap[] = {{BDA, BDA+32, GPU}, {BDA+16, BDA+48, GPU+128}};
    const oot_bda_move wrapped = {BDA, BDA+32, UINT64_MAX-15};
    const oot_bda_move unaligned = {BDA+4, BDA+32, GPU};
    assert(!oot_remap_table(src, base_count, overlap, 2, out));
    assert(!oot_remap_table(src, base_count, &wrapped, 1, out));
    assert(!oot_remap_table(src, base_count, &unaligned, 1, out));
    assert(!oot_remap_table(src, DMSH_GMEM_MAP_ENTRIES+1, moves, 1, out));
    base_map[1].delta = UINT64_MAX-15-BASE;  // host address plus range wraps
    assert(!oot_remap_table(src, base_count, moves, 1, out));
    base_map[1].delta = (uint64_t)BDA+4-BASE;  // unaligned guest split
    assert(!oot_remap_table(src, base_count, moves, 1, out));
    base_map[1] = saved[1];
    base_map[2].lo = BASE+128; // overlapping guest entries
    assert(!oot_remap_table(src, base_count, moves, 1, out));
    // Keep one hole between ranges so no coalescing can hide an overflow.
    for (unsigned i = 1; i < DMSH_GMEM_MAP_ENTRIES; ++i) {
        uint64_t lo = BASE + (i-1)*512;
        base_map[i] = (map_entry){lo, lo+256, (uint64_t)BDA-BASE, 0};
    }
    assert(oot_remap_table(src, DMSH_GMEM_MAP_ENTRIES-2, moves, 1, out));
    assert(address_at(BASE+4092*512) == BDA+4092*512);
    assert(!oot_remap_table(src, DMSH_GMEM_MAP_ENTRIES-1, moves, 1, out));
    assert(!oot_remap_table(src, DMSH_GMEM_MAP_ENTRIES, moves, 1, out));
    setup_map();
    puts("PASS OoT atomic map: aliases, split boundaries, padding, full capacity and overflow");
}

static const uint64_t key = UINT64_C(0xf8965bffbdf51d78);
static nvn_eden_pipeline_info pi;
static void add(eden_entry *e, unsigned off, unsigned n, int atomic) {
    e->buffer = (VkDescriptorBufferInfo){pool.buf, off, n};
    oot_atomic_add(&pool, e->buffer, e, atomic);
}
static void start(void) {
    g_dispatch_ind = 0;
    oot_atomic_start(key, &pi);
}
static void flush(void) {
    if (vk_oot_stage_flush) vk_oot_stage_flush(cmd);
    assert(!vk_oot_stage_flush && !oot_at.count && !oot_at.cb && !timing);
}
static void rejected(eden_entry *e) {
    const int prior = copies;
    oot_atomic_prepare(cmd, key);
    assert(e->buffer.buffer == original && !oot_at.count && copies == prior);
    oot_atomic_post(cmd);
    flush();
}
static void raw_entry(eden_entry *table) {
    table->buffer = (VkDescriptorBufferInfo){original_table, 0, sizeof base_map};
    oot_at.raw = table;
    oot_at.table = original_table;
}
static void test_raw_dispatch(int shared) {
    eden_entry a, table;
    pi.descriptor_buffer = alloc_fail = 0;
    V.has_bda = 1;
    // A failed remap must leave the imported SSBO and original table intact.
    start(); add(&a, 32, 60, 1); raw_entry(&table); rejected(&a);
    assert(table.buffer.buffer == original_table);
    start(); add(&a, 32, 64, 1); raw_entry(&table); oot_at.table = VK_NULL_HANDLE;
    rejected(&a);
    assert(table.buffer.buffer == original_table);

    start(); add(&a, 32, 64, 1); raw_entry(&table);
    oot_atomic_prepare(cmd, key);
    assert(a.buffer.buffer == arena && table.buffer.buffer == staged_table);
    assert(table.buffer.range == sizeof output_map && !table.buffer.offset);
    assert(address_at(BASE+32) == GPU && address_at(ALIAS+512) == GPU+16);
    assert(address_at(BASE+96) == BDA+96);
    scratch[16] = 0xa7;
    oot_atomic_post(cmd);
    if (shared) {
        const int prior = copies;
        // A reader with only a raw pointer still sees its predecessor's bytes.
        start(); raw_entry(&table); oot_atomic_prepare(cmd, key);
        assert(table.buffer.buffer == staged_table && address_at(ALIAS+48) == GPU+16);
        assert(oot_at.count == 1 && copies == prior);
        oot_atomic_post(cmd);
        // A failed expansion rolls back the new range and merges only the old one.
        start(); add(&a, 128, 60, 1); raw_entry(&table); rejected(&a);
        assert(table.buffer.buffer == original_table);
    }
    flush();
    assert(guest[48] == 0xa7);
    pi.descriptor_buffer = 1;
    start(); add(&a, 128, 16, 1); raw_entry(&table);
    oot_atomic_prepare(cmd, key);
    assert(a.addr.address == GPU && table.addr.address == eden_bda(staged_table));
    assert(table.addr.range == sizeof output_map && address_at(ALIAS+128) == GPU);
    oot_atomic_post(cmd); flush();
    puts("PASS OoT atomic raw dispatch: private remap, aliases, descriptor buffers and rollback");
}
int main(void) {
    test_remap();
    const char *mode = getenv("SNAPRYU_OOT_ATOMIC");
    int shared = !mode || (*mode != '0' && *mode != '1');
    V.props.limits.minStorageBufferOffsetAlignment = 16;
    V.props.limits.maxStorageBufferRange = 1u<<27;
    memset(guest, 0x11, sizeof guest);
    eden_entry a, b;
    start(); add(&a, 32, 64, 1); rejected(&a);
    assert(!objects && !rewinds);
    active = 1;
    if (mode && *mode == '0') {
        start(); add(&a, 32, 64, 1); rejected(&a);
        assert(!objects && !rewinds);
        puts("PASS OoT atomic disabled: unchanged descriptors and no allocation");
        return 0;
    }
    // Partial overlaps, non-atomic data, non-imported pools, invalid bounds.
    start(); add(&a, 32, 64, 1); add(&b, 80, 64, 1); rejected(&a);
    assert(b.buffer.buffer == original);
    start(); add(&a, 32, 64, 0); rejected(&a);
    pool.zero_copy = 0; start(); add(&a, 32, 64, 1); rejected(&a); pool.zero_copy = 1;
    start(); add(&a, sizeof guest-16, 32, 1); rejected(&a);
    start(); add(&a, 32, 63, 1); rejected(&a);
    start(); add(&a, 32, 64, 1); oot_atomic_exclude(BASE+64, 4); rejected(&a);
    start(); add(&a, 32, 64, 1);
    for (int i = 0; i < OOT_ATOMIC_BINDS; ++i) oot_atomic_exclude(BASE+128, 4);
    rejected(&a);
    oot_atomic_start(UINT64_C(0x6e28359aa3558f61), &pi); add(&a, 32, 64, 1); rejected(&a);
    for (int i = 0; i < 3; ++i) {
        start(); add(&a, 32, 64, 1);
        g_dispatch_ind = 1;
        g_dispatch_indaddr = (i == 0 ? BASE : i == 1 ? ALIAS : 0x400000)+24;
        rejected(&a); // group count Z overlaps, or the indirect address is unknown
    }
    alloc_fail = 1; start(); add(&a, 32, 64, 1); rejected(&a); alloc_fail = 0;
    pi.descriptor_buffer = no_bda = 1;
    start(); add(&a, 32, 64, 1); rejected(&a);
    pi.descriptor_buffer = no_bda = 0;

    // A subrange shares its parent's work buffer. Test a partial last workgroup,
    // an initial store and CPU updates on untouched bytes in the same word.
    start(); add(&a, 32, 1028, 1); add(&b, 48, 16, 0);
    oot_atomic_prepare(cmd, key);
    assert(a.buffer.buffer == arena && !a.buffer.offset && b.buffer.buffer == arena);
    assert(b.buffer.offset == 16 && b.buffer.range == 16 && copies == 2);
    VkBuffer store = original;
    VkDeviceSize off = 48;
    oot_atomic_first(BASE+48, &store, &off);
    assert(store == arena && off == 16);
    scratch[off] = 0x22; scratch[off+2] = 0x33; scratch[1027] = 0x88;
    guest[49] = 0x55; guest[51] = 0x66; guest[52] = 0x77;
    oot_atomic_post(cmd);
    assert(merges == !shared);
    if (shared) {
        assert(vk_oot_stage_flush && guest[48] == 0x11);
        vk_oot_stage_flush(other);
        assert(!merges && oot_at.count == 1);
        const int previous = rewinds;
        start(); add(&b, 48, 16, 0);
        oot_atomic_prepare(cmd, key);
        assert(b.buffer.buffer == arena && b.buffer.offset == 16);
        assert(rewinds == previous && copies == 2 && oot_at.reuse == 1);
        oot_atomic_post(cmd);
        // A subsequent indirect consumer must see the result on the original pages.
        start(); add(&a, 32, 1028, 1); g_dispatch_ind = 1; g_dispatch_indaddr = BASE+48;
        rejected(&a);
    }
    flush();
    assert(merges == 1 && guest[48] == 0x22 && guest[49] == 0x55 && guest[50] == 0x33);
    assert(guest[51] == 0x66 && guest[52] == 0x77 && guest[1059] == 0x88 && guest[1060] == 0x11);
    store = original; off = 48; oot_atomic_first(BASE+48, &store, &off);
    assert(store == original && off == 48);

    // Reuse after a boundary, descriptor-buffer addresses and disjoint ranges.
    pi.descriptor_buffer = 1;
    start(); add(&a, 128, 64, 1); add(&b, 192, 64, 1);
    oot_atomic_prepare(cmd, key);
    assert(a.addr.address == GPU && b.addr.address == GPU+128 && b.addr.range == 64);
    scratch[0] = 0xab; scratch[128] = 0xcd;
    oot_atomic_post(cmd);
    flush();
    assert(merges == 3 && copies == 6 && guest[128] == 0xab && guest[192] == 0xcd);
    if (shared) {
        pi.descriptor_buffer = 0;
        start(); add(&a, 256, 64, 1); oot_atomic_prepare(cmd, key);
        scratch[a.buffer.offset+63] = 0xef;
        oot_atomic_post(cmd);
        // A later non-atomic read crossing the boundary must force a merge.
        start(); add(&b, 304, 32, 0); rejected(&b);
        assert(merges == 4 && guest[319] == 0xef);
        // A failed second allocation must preserve earlier descriptor redirects.
        start(); add(&a, 256, 64, 1); oot_atomic_prepare(cmd, key); oot_atomic_post(cmd);
        alloc_fail = 1;
        start(); add(&a, 256, 64, 1); add(&b, 512, 64, 1); oot_atomic_prepare(cmd, key);
        assert(a.buffer.buffer == arena && b.buffer.buffer == original && oot_at.count == 1);
        oot_atomic_post(cmd); flush();
        assert(merges == 5);
    }
    test_raw_dispatch(shared);
    vk_oot_atomic_shutdown();
    assert(!objects && releases == 1 && !used && !oot_merge.state);
    printf("PASS OoT atomic mode %d: aliasing, indirect reads, transfer ordering, merge model, fallback and reset\n", shared ? 2 : 1);
    return 0;
}
