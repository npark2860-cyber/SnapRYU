// SPDX-License-Identifier: GPL-3.0-or-later
// Compile using the SW2 gfx_vk_core.c flags and -UNDEBUG. No GPU required.
#include "../gfx_vk.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef VKLOG
#undef NVNH_HOST_PROPERTIES
#undef vkAllocateMemory
#undef vkFreeMemory
#undef vkCreateBuffer
#undef vkDestroyBuffer
#undef die
#define VKLOG(...) ((void)0)
#define NVNH_HOST_PROPERTIES(f,d,t,p,r) ((r)->memoryTypeBits=1, VK_SUCCESS)
#define POOL_USAGE VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
#define die(...) abort()
enum { S48_MAXR=512, BASE=0x100000, SIZE=0x6000 };
static int cuts, fail_at, private_mask, calls, live, refs, private_live, fences, pending, locked;
static int g_s48_last=42;
static uint64_t g_sparse_align=4096;
static VkMemoryAllocateFlagsInfo g_pool_af;
vkdev_t V;
static int mock_views(const void *addr, uint64_t size, uint64_t *c, int cap) {
    if (size!=SIZE) return 0;
    assert(cap==4);
    c[0]=0x1000; c[1]=0x3000; c[2]=0x4000;
    return cuts;
}
#define nvnh_range_views mock_views
#define nvnh_import_alias(p,n) ((void *)(p))
static int s48_mem(uint8_t *a, uint64_t n, uint32_t bits, VkDeviceSize align,
                   VkDeviceMemory *mem, VkDeviceSize *offset) {
    if ((1<<calls++) & private_mask) return -1;
    *mem=(VkDeviceMemory)1;
    *offset=(uintptr_t)a-BASE;
    refs++;
    return 0;
}
static void s48_unref(int k) { assert(k==42 && !pending && refs>0); --refs; }
static void pool_gpu_addr(vkpool_t *p) { p->gpu=1234; }
uint32_t vk_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) { return 0; }
void vk_queue_lock(void) { assert(!locked); locked=1; }
void vk_queue_unlock(void) { assert(locked); locked=0; }
static VkResult create_buf(const VkBufferCreateInfo *bi, VkBuffer *p) {
    assert(bi->size==SIZE && bi->flags==VK_BUFFER_CREATE_SPARSE_BINDING_BIT);
    if (fail_at==1) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    ++live; *p=(VkBuffer)1; return VK_SUCCESS;
}
static VkResult allocate(VkDeviceMemory *m) {
    if (fail_at==3) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *m=(VkDeviceMemory)(uintptr_t)(2+private_live++); return VK_SUCCESS;
}
static VkResult create_fence(VkFence *f) {
    if (fail_at==4) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *f=(VkFence)1; ++fences; return VK_SUCCESS;
}
static VkResult p_vkQueueBindSparse(VkQueue q, uint32_t count, const VkBindSparseInfo *bs, VkFence f) {
    assert(locked && count==1 && f && bs->bufferBindCount==1);
    const VkSparseBufferMemoryBindInfo *bb=bs->pBufferBinds;
    assert(bb->bindCount==cuts+1u && bb->buffer);
    uint64_t at=0;
    for (int i=0;i<=cuts;i++) {
        const VkSparseMemoryBind *b=bb->pBinds+i;
        assert(b->resourceOffset==at && b->size==(cuts==2 ? (i+1)*4096 : (i==0 || i==2 ? 4096 : 8192)) && b->memory);
        assert(b->memoryOffset==((private_mask&(1<<i)) ? 0 : at));
        at+=b->size;
    }
    assert(at==SIZE);
    if (fail_at==5) return VK_ERROR_OUT_OF_HOST_MEMORY;
    pending=1;
    return VK_SUCCESS;
}
static VkResult wait_fence_mock(void) {
    assert(pending && !locked);
    if (fail_at==6) return VK_TIMEOUT;
    pending=0; return VK_SUCCESS;
}
static VkResult drain_mock(void) {
    assert(pending && locked && fail_at==6);
    pending=0; return VK_SUCCESS;
}
#define vkCreateBuffer(d,b,a,p) create_buf((b),(p))
#define vkGetBufferMemoryRequirements(d,b,r) (*(r)=(VkMemoryRequirements){SIZE,fail_at==2?8192:4096,1})
#define vkAllocateMemory(d,i,a,m) ((void)(i),allocate(m))
#define vkCreateFence(d,i,a,f) ((void)(i),create_fence(f))
#define vkWaitForFences(...) wait_fence_mock()
#define vkQueueWaitIdle(q) drain_mock()
#define vkDestroyFence(d,f,a) do { assert(!pending && fences==1); --fences; } while(0)
#define vkDestroyBuffer(d,b,a) do { assert(!pending && live==1); --live; } while(0)
#define vkFreeMemory(d,m,a) do { assert(!live && !pending && private_live>0); --private_live; } while(0)
#include "../oot_sparse_bridge.h"

int main(void) {
    V.has_bda=1; V.host_align=4096;
    uint64_t n[3], bad[3]={4096,4096,0};
    assert(!oot_segments(SIZE,bad,2,4096,n));
    bad[1]=SIZE; assert(!oot_segments(SIZE,bad,2,4096,n));
    bad[1]=8193; assert(!oot_segments(SIZE,bad,2,4096,n));
    int tests=0;
    for (cuts=0;cuts<5;++cuts) for (private_mask=0;private_mask<16;++private_mask)
    for (fail_at=0;fail_at<7;++fail_at) {
        vkpool_t p={.lo=BASE,.hi=BASE+SIZE,.base=BASE,.end=BASE+SIZE};
        calls=0;
        const int ok=oot_sparse_views(&p,p.lo,p.hi);
        int mask = private_mask & ((1<<(cuts+1))-1);
        assert(ok==((cuts==2 || cuts==3) && __builtin_popcount(mask)<=2 && (!fail_at || (fail_at==3 && !mask))));
        if (ok) {
            assert(p.zero_copy && p.buf && p.gpu && refs+private_live==cuts+1);
            vkDestroyBuffer(V.dev,p.buf,NULL);
            if (p.mem) vkFreeMemory(V.dev,p.mem,NULL);
            if (p.mem2) vkFreeMemory(V.dev,p.mem2,NULL);
            if (p.s48) s48_unref(p.s48-1);
            if (p.s48b) s48_unref(p.s48b-1);
            if (p.s48c) s48_unref(p.s48c-1);
            if (p.s48d) s48_unref(p.s48d-1);
        } else assert(!p.buf && !p.mem && !p.mem2 && !p.s48 && !p.s48b && !p.s48c && !p.s48d);
        assert(!live && !pending && !locked && !fences && !private_live && !refs);
        ++tests;
    }
    printf("PASS OoT sparse bridge: %d mock ownership/rollback cases\n",tests);
    return 0;
}
