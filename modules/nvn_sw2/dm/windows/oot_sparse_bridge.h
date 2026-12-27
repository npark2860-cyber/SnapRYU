// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Request one extra cut to detect truncated results. Four cached import
// references fit in vkpool_t using the padding before stamp on ARM64.
enum { OOT_VIEWS = 4 };
static int oot_segments(uint64_t bytes, const uint64_t *cuts, int count,
                        uint64_t align, uint64_t *sizes) {
    if (count < 2 || count >= OOT_VIEWS || !align) return 0;
    uint64_t prev = 0;
    for (int i=0; i<=count; ++i) {
        uint64_t next = i<count ? cuts[i] : bytes;
        if (next<=prev || next>bytes || next%align) return 0;
        sizes[i] = next-prev;
        prev = next;
    }
    return 1;
}

// The caller holds the pool write lock. Each successful s48_mem owns one
// reference, even if two pieces use the same import. Keep up to two private
// imports in the existing mem/mem2 slots, with no change to vkpool_t size.
static int oot_sparse_views(vkpool_t *p, uint64_t lo, uint64_t hi) {
    _Static_assert(S48_MAXR <= UINT16_MAX, "s48c and s48d must hold a one-based range index");
    if (hi <= lo || lo != p->lo || hi != p->hi || lo < p->base || hi > p->end ||
        ((lo | hi) & 4095) || !V.has_bda) return 0;
    uint64_t cuts[OOT_VIEWS] = {0}, n[OOT_VIEWS], ignored;
    const int count = nvnh_range_views((const void *)(uintptr_t)lo, hi - lo, cuts, OOT_VIEWS);
    if (!oot_segments(hi-lo, cuts, count, g_sparse_align, n)) return 0;
    const int views = count+1;
    const uint64_t offsets[OOT_VIEWS] = {0, cuts[0], cuts[1], cuts[2]};
    uint8_t *alias[OOT_VIEWS];
    for (int k=0; k<views; ++k) {
        const void *guest = (const void *)(uintptr_t)(lo + offsets[k]);
        if ((n[k] & 4095) || nvnh_range_views(guest, n[k], &ignored, 1)) return 0;
        alias[k] = nvnh_import_alias(guest, n[k]);
        const uintptr_t addr = (uintptr_t)alias[k];
        if (!addr || n[k] > UINTPTR_MAX - addr ||
            (V.host_align && ((addr | n[k]) % V.host_align)) ||
            nvnh_range_views(alias[k], n[k], &ignored, 1)) return 0;
        for (int j=0; j<k; ++j) {
            const uintptr_t other = (uintptr_t)alias[j];
            if (addr < other + n[j] && other < addr + n[k]) return 0;
        }
    }
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb,
        VK_BUFFER_CREATE_SPARSE_BINDING_BIT, hi-lo, POOL_USAGE, VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(V.dev, &bi, NULL, &buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(V.dev, buf, &req);
    VkSparseMemoryBind binds[OOT_VIEWS] = {0};
    VkDeviceMemory own[2] = {0};
    int refs[OOT_VIEWS] = {0}, owned = 0;
    VkFence fence = VK_NULL_HANDLE;
    if (req.size != hi-lo || !oot_segments(hi-lo, cuts, count, req.alignment, n)) goto fail;
    for (int k=0; k<views; ++k) {
        VkSparseMemoryBind *b = &binds[k];
        b->resourceOffset = offsets[k];
        b->size = n[k];
        if (!s48_mem(alias[k], n[k], req.memoryTypeBits, req.alignment, &b->memory, &b->memoryOffset)) {
            refs[k] = g_s48_last + 1;
            continue;
        }
        // A piece can straddle two previously imported s48 windows.
        if (owned == 2) goto fail;
        VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (NVNH_HOST_PROPERTIES((PFN_vkGetMemoryHostPointerPropertiesEXT)V.get_host_ptr_props,
            V.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, alias[k], &hp)) goto fail;
        uint32_t type = vk_mem_type(hp.memoryTypeBits & req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        if (type == UINT32_MAX) goto fail;
        VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
            &g_pool_af, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, alias[k]};
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, n[k], type};
        if (vkAllocateMemory(V.dev, &ai, NULL, &b->memory) != VK_SUCCESS) goto fail;
        b->memoryOffset = 0;
        own[owned++] = b->memory;
    }
    VkSparseBufferMemoryBindInfo bb = {buf, (uint32_t)views, binds};
    VkBindSparseInfo bs = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, NULL, 0, NULL, 1, &bb};
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(V.dev, &fi, NULL, &fence) != VK_SUCCESS) {
        fence = VK_NULL_HANDLE;
        goto fail;
    }
    vk_queue_lock();
    VkResult result = p_vkQueueBindSparse(V.q, 1, &bs, fence);
    vk_queue_unlock();
    if (result != VK_SUCCESS) goto fail;
    result = vkWaitForFences(V.dev, 1, &fence, VK_TRUE, 2000000000ull);
    if (result != VK_SUCCESS) {
        // A timeout leaves the bind pending. Retire it before freeing any
        // object. This recovery only runs on a failed sparse attempt.
        vk_queue_lock();
        VkResult idle = vkQueueWaitIdle(V.q);
        vk_queue_unlock();
        if (idle != VK_SUCCESS && idle != VK_ERROR_DEVICE_LOST)
            die("[vk] OoT sparse binding could not be retired (%d)", (int)idle);
        goto fail;
    }
    vkDestroyFence(V.dev, fence, NULL);
    p->buf = buf;
    p->mem = own[0];
    p->mem2 = own[1];
    p->s48 = refs[0];
    p->s48b = refs[1];
    p->s48c = (uint16_t)refs[2];
    p->s48d = (uint16_t)refs[3];
    p->zero_copy = 1;
    pool_gpu_addr(p);
    static int logged;
    if (logged++ < 32) VKLOG("%s %#llx +%#llx, %d cached imports",
        views==4 ? "OoT R10: four-view bridge" : "OoT R9: three-view bridge",
        (unsigned long long)lo, (unsigned long long)(hi-lo), views-owned);
    return 1;
fail:
    if (fence) vkDestroyFence(V.dev, fence, NULL);
    vkDestroyBuffer(V.dev, buf, NULL);
    for (int k=0; k<owned; ++k) vkFreeMemory(V.dev, own[k], NULL);
    for (int k=0; k<views; ++k) if (refs[k]) s48_unref(refs[k]-1);
    return 0;
}
