// Separate diagnostic link only. Bounded storage; never changes a Vulkan
// result.
#define WIN32_LEAN_AND_MEAN
#define PSAPI_VERSION 2
#include <windows.h>

#include <psapi.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "os_mem_snapshot.h"
#define CAP 512
#define ITEMS 24
// All on-disk records are exactly 128 little-endian uint64 words.
typedef struct {
  uint64_t w[128];
} GE;
enum {
  VERSION = 0,
  KIND,
  ID,
  BEGIN,
  END,
  RESULT,
  DEVICE,
  QUEUE,
  TID,
  FENCE,
  FLAGS,
  TOTAL,
  STORED,
  DROPPED,
  LAST_SUBMIT,
  FREED_BYTES,
  FREE_CALLS,
  UNKNOWN_FREES,
  CALLER,
  PHASE,
  FIRST_ERROR,
  GENERATION
};
enum {
  SUBMIT = 1,
  SUBMIT2,
  PRESENT,
  WAIT,
  COUNTER,
  FENCE_WAIT,
  FENCE_STATUS,
  QUEUE_IDLE,
  DEVICE_IDLE,
  ALLOCATE,
  FREE,
  BIND_SPARSE
};
enum { CMD = 1, SEM_WAIT, SEM_SIGNAL, PRESENT_IMAGE, FENCE_ITEM };
typedef struct {
  VkDevice device;
  VkPhysicalDevice physical;
  VkInstance instance;
  uint64_t generation;
  int budget, fault_enabled;
  uint64_t last_submit;
  GE last_ok;
  volatile LONG active;
} GD;
typedef struct {
  VkQueue q;
  GD *d;
  volatile LONG published;
} GQ;
typedef struct {
  VkDevice device;
  VkDeviceMemory memory;
  uint64_t size, generation, epoch;
} GM;
static GD gd[8];
static GQ gq[64];
static GM gm[16384];
static GE ring[CAP], snapshot[CAP], last_snapshot[8];
static volatile LONG lock_record, lock_owner, dumped, dump_busy, device_slots, queue_slots;
static volatile LONG64 next_id, record_count, drops, owner_epoch, free_bytes,
    free_calls, unknown_frees, first_error;
static PFN_vkGetInstanceProcAddr real_gipa;
static PFN_vkGetDeviceProcAddr real_gdpa;
static VkInstance last_instance;
static HANDLE file = INVALID_HANDLE_VALUE;
typedef struct { VkPhysicalDevice physical; VkInstance instance; volatile LONG published; } GP;
static GP physicals[64];static volatile LONG physical_slots;
static VkInstance instance_for(VkPhysicalDevice p) {
  for(int i=63;i>=0;i--)if(InterlockedCompareExchange(&physicals[i].published,0,0)&&physicals[i].physical==p)return physicals[i].instance;
  return last_instance;
}
static VKAPI_ATTR VkResult VKAPI_CALL hEnumerate(VkInstance instance,uint32_t *count,VkPhysicalDevice *out) {
  VkResult r=((PFN_vkEnumeratePhysicalDevices)real_gipa(instance,"vkEnumeratePhysicalDevices"))(instance,count,out);
  if(out&&(r==VK_SUCCESS||r==VK_INCOMPLETE))for(uint32_t j=0;j<*count;j++){
    int found=0;for(unsigned i=0;i<64;i++)if(InterlockedCompareExchange(&physicals[i].published,0,0)&&physicals[i].physical==out[j]&&physicals[i].instance==instance){found=1;break;}
    if(!found){LONG i=InterlockedIncrement(&physical_slots)-1;if(i<64){physicals[i].physical=out[j];physicals[i].instance=instance;InterlockedExchange(&physicals[i].published,1);}else InterlockedIncrement64(&drops);}
  }
  return r;
}
static uint64_t now(void) {
  LARGE_INTEGER q;
  QueryPerformanceCounter(&q);
  return (uint64_t)q.QuadPart;
}
static GD *dev(VkDevice d) {
  for (int i = 7; i >= 0; i--)
    if (InterlockedCompareExchange(&gd[i].active, 0, 0) && gd[i].device == d)
      return &gd[i];
  return NULL;
}
static GD *queue(VkQueue q) {
  for (int i = 63; i >= 0; i--)
    if (InterlockedCompareExchange(&gq[i].published, 0, 0) && gq[i].d && InterlockedCompareExchange(&gq[i].d->active, 0, 0) && gq[i].q == q)
      return gq[i].d;
  return NULL;
}
static PFN_vkVoidFunction raw(GD *d, const char *name) {
  return d ? real_gdpa(d->device, name) : real_gipa(last_instance, name);
}
static GE start(unsigned kind, GD *d, VkQueue q, uint64_t fence, void *caller) {
  GE e = {0};
  e.w[VERSION] = 1;
  e.w[KIND] = kind;
  e.w[ID] = (uint64_t)InterlockedIncrement64(&next_id);
  e.w[BEGIN] = now();
  e.w[RESULT] = INT32_MAX;
  e.w[DEVICE] = d ? (uintptr_t)d->device : 0;
  e.w[GENERATION] = d ? d->generation : 0;
  e.w[QUEUE] = (uintptr_t)q;
  e.w[TID] = GetCurrentThreadId();
  e.w[FENCE] = fence;
  e.w[CALLER] = (uintptr_t)caller;
  return e;
}
static void item(GE *e, unsigned kind, unsigned group, uint64_t handle,
                 uint64_t value) {
  uint64_t n = e->w[TOTAL]++;
  if (n < ITEMS) {
    uint64_t *p = e->w + 32 + n * 4;
    p[0] = kind;
    p[1] = group;
    p[2] = handle;
    p[3] = value;
    e->w[STORED]++;
  }
}
static void publish(GE *e, GD *d) {
  if (InterlockedCompareExchange(&lock_record, 1, 0)) {
    InterlockedIncrement64(&drops);
    return;
  }
  e->w[DROPPED] = (uint64_t)InterlockedCompareExchange64(&drops, 0, 0);
  e->w[FIRST_ERROR] =
      (uint64_t)InterlockedCompareExchange64(&first_error, 0, 0);
  if (d) {
    e->w[LAST_SUBMIT] = d->last_submit;
    if (e->w[PHASE] && e->w[RESULT] == 0 &&
        (e->w[KIND] == SUBMIT || e->w[KIND] == SUBMIT2 ||
         e->w[KIND] == BIND_SPARSE)) {
      d->last_submit = e->w[ID];
      d->last_ok = *e;
    }
  }
  ring[(uint64_t)record_count++ % CAP] = *e;
  InterlockedExchange(&lock_record, 0);
}
static void write_record(GE *e) {
  DWORD written;
  if (file != INVALID_HANDLE_VALUE)
    WriteFile(file, e, sizeof(*e), &written, NULL);
}
#ifdef SPARSE_LIFETIME_DIAG
#include "sparse_lifetime.inc"
#endif
static void memory_snapshot(GE *e,GD*d){
  GE os = {0};
  os.w[VERSION] = 1;
  os.w[KIND] = 103;
  os.w[ID] = e->w[ID];
  os.w[BEGIN] = now();
  OsMemSnapshot snap = os_mem_snapshot_capture();
  os.w[32] = snap.phys_ok;
  os.w[33] = snap.physical.ullTotalPhys;
  os.w[34] = snap.physical.ullAvailPhys;
  os.w[35] = snap.sys_ok;
  os.w[36] = snap.system.PageSize;
  os.w[37] = snap.system.CommitTotal;
  os.w[38] = snap.system.CommitLimit;
  os.w[39] = snap.proc_ok;
  os.w[40] = snap.process.PrivateUsage;
  os.w[41] = snap.process.WorkingSetSize;
  os.w[END] = now();
  os.w[31] = e->w[ID];os.w[24]=e->w[24];
  write_record(&os);
  GE budget = {0};
  budget.w[VERSION] = 1;
  budget.w[KIND] = 104;
  budget.w[ID] = e->w[ID];
  budget.w[BEGIN] = now();
  if (d && d->budget) {
    PFN_vkGetPhysicalDeviceMemoryProperties2 f =
        (PFN_vkGetPhysicalDeviceMemoryProperties2)real_gipa(
            d->instance, "vkGetPhysicalDeviceMemoryProperties2");
    if (!f)
      f = (PFN_vkGetPhysicalDeviceMemoryProperties2)real_gipa(
          d->instance, "vkGetPhysicalDeviceMemoryProperties2KHR");
    if (f) {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = {
          .sType =
              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
      VkPhysicalDeviceMemoryProperties2 m2 = {
          .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
          .pNext = &b};
      f(d->physical, &m2);
      budget.w[FLAGS] = 0;
      for (uint32_t i = 0;
           i < m2.memoryProperties.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS;
           i++) {
        budget.w[32 + i * 3] = i;
        budget.w[33 + i * 3] = b.heapUsage[i];
        budget.w[34 + i * 3] = b.heapBudget[i];
        if(b.heapBudget[i]) budget.w[FLAGS]=1;
      }
      budget.w[TOTAL] = m2.memoryProperties.memoryHeapCount;
    }
  }
  budget.w[END] = now();
  budget.w[31] = e->w[ID];budget.w[24]=e->w[24];
  write_record(&budget);
}
static void loss(GE *e, GD *d) {
  LONG bit = e->w[RESULT] == (uint64_t)(int64_t)VK_ERROR_DEVICE_LOST ? 2 : 1;
  if(e->w[KIND]==244)bit=4;
  if(e->w[KIND]==245)bit=8;
  LONG before;
  do {
    before = InterlockedCompareExchange(&dumped, 0, 0);
    if (before & bit)
      return;
  } while (InterlockedCompareExchange(&dumped, before | bit, before) != before);
  // Persist the error before optional history copies or driver queries.
  GE root = *e;
  root.w[KIND] = 100;
  root.w[25] = e->w[KIND];
  root.w[31] = e->w[ID];
  write_record(&root);
  if (InterlockedCompareExchange(&dump_busy, 1, 0))
    return;
  GE meta = {0};
  meta.w[VERSION] = 1;
  meta.w[KIND] = 101;
  meta.w[ID] = e->w[ID];
  meta.w[BEGIN] = now();
  uint64_t n = 0;
  int captured = 0;
  if (!InterlockedCompareExchange(&lock_record, 1, 0)) {
    uint64_t count = (uint64_t)record_count;
    n = count < CAP ? count : CAP;
    for (uint64_t i = 0; i < n; i++)
      snapshot[i] = ring[(count - n + i) % CAP];
    for (unsigned i = 0; i < 8; i++)
      last_snapshot[i] = gd[i].last_ok;
    captured = 1;
    InterlockedExchange(&lock_record, 0);
  }
  meta.w[FLAGS] = captured;
  meta.w[TOTAL] = n;
  meta.w[DROPPED] = (uint64_t)InterlockedCompareExchange64(&drops, 0, 0);
  meta.w[FREED_BYTES] =
      (uint64_t)InterlockedCompareExchange64(&free_bytes, 0, 0);
  meta.w[FREE_CALLS] =
      (uint64_t)InterlockedCompareExchange64(&free_calls, 0, 0);
  meta.w[UNKNOWN_FREES] =
      (uint64_t)InterlockedCompareExchange64(&unknown_frees, 0, 0);
  meta.w[END] = now();
  meta.w[31] = e->w[ID];
  write_record(&meta);
  if (captured) {
    for (uint64_t i = 0; i < n; i++) {
      snapshot[i].w[31] = e->w[ID];
      write_record(&snapshot[i]);
    }
    for (unsigned i = 0; i < 8; i++)
      if (last_snapshot[i].w[ID]) {
        last_snapshot[i].w[25] = last_snapshot[i].w[KIND];
        last_snapshot[i].w[KIND] = 102;
        last_snapshot[i].w[31] = e->w[ID];
        write_record(&last_snapshot[i]);
      }
  }
  memory_snapshot(e,d);
  GE fault = {0};
  fault.w[VERSION] = 1;
  fault.w[KIND] = 105;
  fault.w[ID] = e->w[ID];
  fault.w[BEGIN] = now();
  fault.w[RESULT] = INT32_MAX;
  fault.w[FLAGS] = d ? d->fault_enabled : 0;
  if (d && d->fault_enabled && e->w[RESULT] == (uint64_t)(int64_t)VK_ERROR_DEVICE_LOST) {
    PFN_vkGetDeviceFaultInfoEXT f = (PFN_vkGetDeviceFaultInfoEXT)real_gdpa(
        d->device, "vkGetDeviceFaultInfoEXT");
    if (f) {
      VkDeviceFaultCountsEXT counts = {
          .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
      fault.w[26] = 1;
      VkResult r = f(d->device, &counts, NULL);
      fault.w[RESULT] = (uint64_t)(int64_t)r;
      fault.w[32] = counts.addressInfoCount;
      fault.w[33] = counts.vendorInfoCount;
      fault.w[34] = counts.vendorBinarySize;
    }
  }
  fault.w[END] = now();
  fault.w[31] = e->w[ID];
  write_record(&fault);
#ifdef SPARSE_LIFETIME_DIAG
  sl_dump(e);
#endif
  GE done = {0};
  done.w[VERSION] = 1;
  done.w[KIND] = 199;
  done.w[ID] = e->w[ID];
  done.w[31] = e->w[ID];
  write_record(&done);
  InterlockedExchange(&dump_busy, 0);
}
#ifdef IMAGE_FAILURE_DIAG
#include "image_failure.inc"
#endif
static VkResult finish(GE *e, GD *d, VkResult r) {
  e->w[END] = now();
  e->w[RESULT] = (uint64_t)(int64_t)r;
  e->w[PHASE] = 1;
  e->w[FREED_BYTES] = (uint64_t)InterlockedCompareExchange64(&free_bytes, 0, 0);
  e->w[FREE_CALLS] = (uint64_t)InterlockedCompareExchange64(&free_calls, 0, 0);
  e->w[UNKNOWN_FREES] =
      (uint64_t)InterlockedCompareExchange64(&unknown_frees, 0, 0);
  int execution = e->w[KIND] <= DEVICE_IDLE || e->w[KIND] == BIND_SPARSE;
  if (r < 0 && execution)
    InterlockedCompareExchange64(&first_error, (LONG64)e->w[ID], 0);
  publish(e, d);
  if (r < 0 && execution)
    loss(e, d);
  return r;
}
static void submits(GE *e, uint32_t n, const VkSubmitInfo *s) {
  for (uint32_t i = 0; i < n; i++) {
    const VkTimelineSemaphoreSubmitInfo *t = NULL;
    for (const VkBaseInStructure *p = s[i].pNext; p; p = p->pNext)
      if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        t = (const void *)p;
    for (uint32_t j = 0; j < s[i].commandBufferCount; j++)
      item(e, CMD, i, (uintptr_t)s[i].pCommandBuffers[j], 0);
    for (uint32_t j = 0; j < s[i].waitSemaphoreCount; j++)
      item(e, SEM_WAIT, i, (uintptr_t)s[i].pWaitSemaphores[j],
           t && j < t->waitSemaphoreValueCount ? t->pWaitSemaphoreValues[j]
                                               : UINT64_MAX);
    for (uint32_t j = 0; j < s[i].signalSemaphoreCount; j++)
      item(e, SEM_SIGNAL, i, (uintptr_t)s[i].pSignalSemaphores[j],
           t && j < t->signalSemaphoreValueCount ? t->pSignalSemaphoreValues[j]
                                                 : UINT64_MAX);
  }
}
static VKAPI_ATTR VkResult VKAPI_CALL hSubmit(VkQueue q, uint32_t n,
                                              const VkSubmitInfo *s,
                                              VkFence f) {
  GD *d = queue(q);
  GE e = start(SUBMIT, d, q, (uintptr_t)f, __builtin_return_address(0));
  submits(&e, n, s);
#ifdef SPARSE_LIFETIME_DIAG
  for(uint32_t i=0;i<n;i++)for(uint32_t j=0;j<s[i].commandBufferCount;j++)sl_submit(&e,s[i].pCommandBuffers[j],i);
#endif
  publish(&e, d);
  VkResult r = ((PFN_vkQueueSubmit)raw(d, "vkQueueSubmit"))(q, n, s, f);
  return finish(&e, d, r);
}
static VKAPI_ATTR VkResult VKAPI_CALL hSubmit2(VkQueue q, uint32_t n,
                                               const VkSubmitInfo2 *s,
                                               VkFence f) {
  GD *d = queue(q);
  GE e = start(SUBMIT2, d, q, (uintptr_t)f, __builtin_return_address(0));
  for (uint32_t i = 0; i < n; i++) {
    for (uint32_t j = 0; j < s[i].commandBufferInfoCount; j++)
      item(&e, CMD, i, (uintptr_t)s[i].pCommandBufferInfos[j].commandBuffer, 0);
    for (uint32_t j = 0; j < s[i].waitSemaphoreInfoCount; j++)
      item(&e, SEM_WAIT, i, (uintptr_t)s[i].pWaitSemaphoreInfos[j].semaphore,
           s[i].pWaitSemaphoreInfos[j].value);
    for (uint32_t j = 0; j < s[i].signalSemaphoreInfoCount; j++)
      item(&e, SEM_SIGNAL, i,
           (uintptr_t)s[i].pSignalSemaphoreInfos[j].semaphore,
           s[i].pSignalSemaphoreInfos[j].value);
  }
  publish(&e, d);
#ifdef SPARSE_LIFETIME_DIAG
  for(uint32_t i=0;i<n;i++)for(uint32_t j=0;j<s[i].commandBufferInfoCount;j++)sl_submit(&e,s[i].pCommandBufferInfos[j].commandBuffer,i);
#endif
  PFN_vkQueueSubmit2 p = (PFN_vkQueueSubmit2)raw(d, "vkQueueSubmit2");
  if (!p)
    p = (PFN_vkQueueSubmit2)raw(d, "vkQueueSubmit2KHR");
  return finish(&e, d, p(q, n, s, f));
}
static VKAPI_ATTR VkResult VKAPI_CALL hPresent(VkQueue q,
                                               const VkPresentInfoKHR *p) {
  GD *d = queue(q);
  GE e = start(PRESENT, d, q, 0, __builtin_return_address(0));
  for (uint32_t i = 0; i < p->waitSemaphoreCount; i++)
    item(&e, SEM_WAIT, 0, (uintptr_t)p->pWaitSemaphores[i], UINT64_MAX);
  for (uint32_t i = 0; i < p->swapchainCount; i++)
    item(&e, PRESENT_IMAGE, i, (uintptr_t)p->pSwapchains[i],
         p->pImageIndices[i]);
  publish(&e, d);
  VkResult r = ((PFN_vkQueuePresentKHR)raw(d, "vkQueuePresentKHR"))(q, p);
  return finish(&e, d, r);
}
static VKAPI_ATTR VkResult VKAPI_CALL hWait(VkDevice v,
                                            const VkSemaphoreWaitInfo *p,
                                            uint64_t timeout) {
  GD *d = dev(v);
  GE e = start(WAIT, d, NULL, 0, __builtin_return_address(0));
  e.w[FLAGS] = p->flags;
  e.w[22] = timeout;
  for (uint32_t i = 0; i < p->semaphoreCount; i++)
    item(&e, SEM_WAIT, 0, (uintptr_t)p->pSemaphores[i], p->pValues[i]);
  publish(&e, d);
  PFN_vkWaitSemaphores f = (PFN_vkWaitSemaphores)raw(d, "vkWaitSemaphores");
  if (!f)
    f = (PFN_vkWaitSemaphores)raw(d, "vkWaitSemaphoresKHR");
  return finish(&e, d, f(v, p, timeout));
}
static VKAPI_ATTR VkResult VKAPI_CALL hCounter(VkDevice v, VkSemaphore sem,
                                               uint64_t *value) {
  GD *d = dev(v);
  GE e = start(COUNTER, d, NULL, 0, __builtin_return_address(0));
  PFN_vkGetSemaphoreCounterValue f =
      (PFN_vkGetSemaphoreCounterValue)raw(d, "vkGetSemaphoreCounterValue");
  if (!f)
    f = (PFN_vkGetSemaphoreCounterValue)raw(d, "vkGetSemaphoreCounterValueKHR");
  VkResult r = f(v, sem, value);
  item(&e, SEM_SIGNAL, 0, (uintptr_t)sem,
       r == VK_SUCCESS ? *value : UINT64_MAX);
  return finish(&e, d, r);
}
static VKAPI_ATTR VkResult VKAPI_CALL hFences(VkDevice v, uint32_t n,
                                              const VkFence *f, VkBool32 all,
                                              uint64_t timeout) {
  GD *d = dev(v);
  GE e = start(FENCE_WAIT, d, NULL, 0, __builtin_return_address(0));
  e.w[FLAGS] = all;
  e.w[22] = timeout;
  for (uint32_t i = 0; i < n; i++)
    item(&e, FENCE_ITEM, 0, (uintptr_t)f[i], 0);
  publish(&e, d);
  return finish(
      &e, d,
      ((PFN_vkWaitForFences)raw(d, "vkWaitForFences"))(v, n, f, all, timeout));
}
static VKAPI_ATTR VkResult VKAPI_CALL hFence(VkDevice v, VkFence f) {
  GD *d = dev(v);
  GE e =
      start(FENCE_STATUS, d, NULL, (uintptr_t)f, __builtin_return_address(0));
  return finish(&e, d,
                ((PFN_vkGetFenceStatus)raw(d, "vkGetFenceStatus"))(v, f));
}
static VKAPI_ATTR VkResult VKAPI_CALL hQueueIdle(VkQueue q) {
  GD *d = queue(q);
  GE e = start(QUEUE_IDLE, d, q, 0, __builtin_return_address(0));
  publish(&e, d);
  return finish(&e, d, ((PFN_vkQueueWaitIdle)raw(d, "vkQueueWaitIdle"))(q));
}
static VKAPI_ATTR VkResult VKAPI_CALL hDeviceIdle(VkDevice v) {
  GD *d = dev(v);
  GE e = start(DEVICE_IDLE, d, NULL, 0, __builtin_return_address(0));
  publish(&e, d);
  return finish(&e, d, ((PFN_vkDeviceWaitIdle)raw(d, "vkDeviceWaitIdle"))(v));
}
static VKAPI_ATTR VkResult VKAPI_CALL hBind(VkQueue q, uint32_t n,
                                            const VkBindSparseInfo *s,
                                            VkFence f) {
  GD *d = queue(q);
  GE e = start(BIND_SPARSE, d, q, (uintptr_t)f, __builtin_return_address(0));
  for (uint32_t i = 0; i < n; i++) {
    const VkTimelineSemaphoreSubmitInfo *t = NULL;
    for (const VkBaseInStructure *p = s[i].pNext; p; p = p->pNext)
      if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
        t = (const void *)p;
    for (uint32_t j = 0; j < s[i].waitSemaphoreCount; j++)
      item(&e, SEM_WAIT, i, (uintptr_t)s[i].pWaitSemaphores[j],
           t && j < t->waitSemaphoreValueCount ? t->pWaitSemaphoreValues[j]
                                               : UINT64_MAX);
    for (uint32_t j = 0; j < s[i].signalSemaphoreCount; j++)
      item(&e, SEM_SIGNAL, i, (uintptr_t)s[i].pSignalSemaphores[j],
           t && j < t->signalSemaphoreValueCount ? t->pSignalSemaphoreValues[j]
                                                 : UINT64_MAX);
  }
  publish(&e, d);
#ifdef SPARSE_LIFETIME_DIAG
  sl_sparse(&e,n,s);
#endif
  return finish(
      &e, d, ((PFN_vkQueueBindSparse)raw(d, "vkQueueBindSparse"))(q, n, s, f));
}
static GM *memory(VkDevice d, VkDeviceMemory m, int create) {
  unsigned h = ((uintptr_t)m >> 4) % 16384;
  GM *empty = NULL;
  for (unsigned i = 0; i < 32; i++) {
    GM *p = &gm[(h + i) % 16384];
    if (p->memory == m && p->device == d)
      return p;
    if (!p->memory && !empty)
      empty = p;
  }
  return create ? empty : NULL;
}
static VKAPI_ATTR VkResult VKAPI_CALL hAlloc(VkDevice v,
                                             const VkMemoryAllocateInfo *p,
                                             const VkAllocationCallbacks *a,
                                             VkDeviceMemory *m) {
  GD *d = dev(v);
  GE e = start(ALLOCATE, d, NULL, 0, __builtin_return_address(0));
  e.w[22] = p->allocationSize;
  e.w[23] = p->memoryTypeIndex;
  VkResult r = ((PFN_vkAllocateMemory)raw(d, "vkAllocateMemory"))(v, p, a, m);
  if (r == VK_SUCCESS) {
    e.w[FENCE] = (uintptr_t)*m;
#ifdef SPARSE_LIFETIME_DIAG
    sl_create(d,SL_MEMORY,(uintptr_t)*m,e.w[ID],p->allocationSize,p->memoryTypeIndex,0,0);
#endif
    if (!InterlockedCompareExchange(&lock_owner, 1, 0)) {
      GM *g = memory(v, *m, 1);
      if (g)
        *g = (GM){v, *m, p->allocationSize, e.w[ID], (uint64_t)InterlockedCompareExchange64(&owner_epoch,0,0)};
      else
        InterlockedIncrement64(&owner_epoch);
      InterlockedExchange(&lock_owner, 0);
    } else
      InterlockedIncrement64(&owner_epoch);
  }
  #ifdef IMAGE_FAILURE_DIAG
  if_alloc(&e,d,r);
  #endif
  return finish(&e, d, r);
}
static VKAPI_ATTR void VKAPI_CALL hFree(VkDevice v, VkDeviceMemory m,
                                        const VkAllocationCallbacks *a) {
  GD *d = dev(v);
  GE e = start(FREE, d, NULL, (uintptr_t)m, __builtin_return_address(0));
  uint64_t size = 0, known = 0;
  if (m && !InterlockedCompareExchange(&lock_owner, 1, 0)) {
    GM *g = memory(v, m, 0);
    if (g) {
      known = g->epoch == (uint64_t)InterlockedCompareExchange64(&owner_epoch,0,0);
      size = known ? g->size : 0;
      e.w[23] = g->generation;
      memset(g, 0, sizeof(*g));
    }
    InterlockedExchange(&lock_owner, 0);
  } else if (m)
    InterlockedIncrement64(&owner_epoch);
  publish(&e, d);
#ifdef SPARSE_LIFETIME_DIAG
  uint64_t sl_expected=sl_capture(d,SL_MEMORY,(uintptr_t)m);
#endif
  ((PFN_vkFreeMemory)raw(d, "vkFreeMemory"))(v, m, a);
#ifdef SPARSE_LIFETIME_DIAG
  sl_destroy_expected(d,SL_MEMORY,(uintptr_t)m,e.w[ID],sl_expected);
#endif
  if (m) {
    InterlockedIncrement64(&free_calls);
    if (known)
      InterlockedAdd64(&free_bytes, (LONG64)size);
    else
      InterlockedIncrement64(&unknown_frees);
  }
  e.w[22] = size;
  e.w[FLAGS] = known;
  finish(&e, d, VK_SUCCESS);
}
static void putqueue(VkQueue q, GD *d) {
  if (!d || queue(q)==d) return;
  LONG i=InterlockedIncrement(&queue_slots)-1;
  if(i>=64){InterlockedIncrement64(&drops);return;}
  gq[i].q=q;gq[i].d=d;InterlockedExchange(&gq[i].published,1);
}
static VKAPI_ATTR void VKAPI_CALL hGetQueue(VkDevice v, uint32_t family,
                                            uint32_t index, VkQueue *q) {
  GD *d = dev(v);
  ((PFN_vkGetDeviceQueue)raw(d, "vkGetDeviceQueue"))(v, family, index, q);
  putqueue(*q, d);
}
static VKAPI_ATTR void VKAPI_CALL hGetQueue2(VkDevice v,
                                             const VkDeviceQueueInfo2 *p,
                                             VkQueue *q) {
  GD *d = dev(v);
  ((PFN_vkGetDeviceQueue2)raw(d, "vkGetDeviceQueue2"))(v, p, q);
  putqueue(*q, d);
}
static VKAPI_ATTR VkResult VKAPI_CALL hCreate(VkPhysicalDevice p,
                                              const VkDeviceCreateInfo *c,
                                              const VkAllocationCallbacks *a,
                                              VkDevice *v) {
  VkResult r = ((PFN_vkCreateDevice)real_gipa(instance_for(p), "vkCreateDevice"))(
      p, c, a, v);
  if (r == VK_SUCCESS) {
    LONG i=InterlockedIncrement(&device_slots)-1;
    if (i<8) {
        gd[i].physical = p;
        gd[i].instance = instance_for(p);
        gd[i].generation = (uint64_t)InterlockedIncrement64(&next_id);
        for (uint32_t j = 0; j < c->enabledExtensionCount; j++)
          if (!strcmp(c->ppEnabledExtensionNames[j],
                      VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
            gd[i].budget = 1;
        for (const VkBaseInStructure *b = c->pNext; b; b = b->pNext)
          if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT)
            gd[i].fault_enabled =
                ((const VkPhysicalDeviceFaultFeaturesEXT *)b)->deviceFault;
        gd[i].device = *v;
        InterlockedExchange(&gd[i].active,1);
      }
  }
  return r;
}
static VKAPI_ATTR void VKAPI_CALL hDestroy(VkDevice v,
                                           const VkAllocationCallbacks *a) {
  GD *d = dev(v);
  ((PFN_vkDestroyDevice)raw(d, "vkDestroyDevice"))(v, a);
  if(d) InterlockedExchange(&d->active,0);
}
static PFN_vkVoidFunction wrap(const char *n, PFN_vkVoidFunction f) {
  if (!f)
    return f;
#define W(name, hook)                                                          \
  if (!strcmp(n, #name))                                                       \
  return (PFN_vkVoidFunction)hook
#ifdef SPARSE_LIFETIME_DIAG
  PFN_vkVoidFunction sf=sl_wrap(n);if(sf)return sf;
#endif
  W(vkQueueSubmit, hSubmit);
  W(vkQueueSubmit2, hSubmit2);
  W(vkQueueSubmit2KHR, hSubmit2);
  W(vkQueuePresentKHR, hPresent);
  W(vkWaitSemaphores, hWait);
  W(vkWaitSemaphoresKHR, hWait);
  W(vkGetSemaphoreCounterValue, hCounter);
  W(vkGetSemaphoreCounterValueKHR, hCounter);
  W(vkWaitForFences, hFences);
  W(vkGetFenceStatus, hFence);
  W(vkQueueWaitIdle, hQueueIdle);
  W(vkDeviceWaitIdle, hDeviceIdle);
  W(vkQueueBindSparse, hBind);
  W(vkAllocateMemory, hAlloc);
  W(vkFreeMemory, hFree);
  W(vkGetDeviceQueue, hGetQueue);
  W(vkGetDeviceQueue2, hGetQueue2);
  W(vkDestroyDevice, hDestroy);
#undef W
  return f;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hGdpa(VkDevice d,
                                                      const char *n) {
  PFN_vkVoidFunction f=real_gdpa(d,n);return dev(d)?wrap(n,f):f;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hGipa(VkInstance i,
                                                      const char *n) {
  PFN_vkVoidFunction f = real_gipa(i, n);
  if (!f)
    return NULL;
  if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)hGipa;
  if (!strcmp(n, "vkEnumeratePhysicalDevices")) return (PFN_vkVoidFunction)hEnumerate;
  if (!strcmp(n, "vkGetDeviceProcAddr")) {
    real_gdpa = (PFN_vkGetDeviceProcAddr)f;
    return (PFN_vkVoidFunction)hGdpa;
  }
  if (!strcmp(n, "vkCreateDevice")) {
    last_instance = i;
    return (PFN_vkVoidFunction)hCreate;
  }
  return wrap(n, f);
}
// Same ABI as Common::DynamicLibrary::GetSymbolAddress(const char*) const.
extern void *
__real__ZNK6Common14DynamicLibrary16GetSymbolAddressEPKc(const void *,
                                                         const char *);
void *__wrap__ZNK6Common14DynamicLibrary16GetSymbolAddressEPKc(const void *self,
                                                               const char *n) {
  void *f = __real__ZNK6Common14DynamicLibrary16GetSymbolAddressEPKc(self, n);
  if (f && !strcmp(n, "vkGetInstanceProcAddr")) {
    real_gipa = (PFN_vkGetInstanceProcAddr)f;
    return (void *)hGipa;
  }
  return f;
}
#ifndef GPU_HISTORY_TEST
__attribute__((constructor)) static void init(void) {
  wchar_t path[32768];
  DWORD n = GetModuleFileNameW(NULL, path, 32680);
  if (!n || n >= 32680)
    return;
  const wchar_t suffix[] = L".gpuhistory-";
  for (unsigned i = 0; i < 12; i++)
    path[n++] = suffix[i];
  wchar_t digits[16];
  unsigned k = 0;
  DWORD pid = GetCurrentProcessId();
  do {
    digits[k++] = (wchar_t)('0' + pid % 10);
    pid /= 10;
  } while (pid);
  while (k)
    path[n++] = digits[--k];
  const wchar_t tail[] = L".bin";
  for (unsigned i = 0; i < 5; i++)
    path[n++] = tail[i];
  file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_NEW,
                     FILE_ATTRIBUTE_NORMAL, NULL);
  GE ready = {0};
  ready.w[VERSION] = 1;
  ready.w[KIND] = 99;
  ready.w[BEGIN] = now();
  LARGE_INTEGER f;
  QueryPerformanceFrequency(&f);
  ready.w[32] = f.QuadPart;
  ready.w[33] = (uintptr_t)GetModuleHandleW(NULL);
  ready.w[34] = GetCurrentProcessId();
  FILETIME utc;GetSystemTimeAsFileTime(&utc);ready.w[35]=((uint64_t)utc.dwHighDateTime<<32)|utc.dwLowDateTime;
  write_record(&ready);
#ifdef SPARSE_LIFETIME_DIAG
  sl_ready();
#endif
}
#endif
