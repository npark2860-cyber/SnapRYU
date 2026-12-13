// Diagnostic-link-only CRT allocation observer. Never link into the normal target.
// No allocator, stdio, symbol engine, exception handler or new-handler in recorder.
#define WIN32_LEAN_AND_MEAN
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#include <stdint.h>
#include <stddef.h>
#include <errno.h>
#include "os_mem_snapshot.h"

void *__real_malloc(size_t);
void *__real_calloc(size_t,size_t);
void *__real_realloc(void*,size_t);
void *__real__aligned_malloc(size_t,size_t);
void *__real__aligned_realloc(void*,size_t,size_t);

static HANDLE ht_file=INVALID_HANDLE_VALUE;
static volatile LONG ht_busy,ht_count,ht_dropped;
static char ht_buffer[24576];
static size_t ht_used;
static void ht_text(const char *s) {
    while (*s && ht_used<sizeof(ht_buffer)-1) ht_buffer[ht_used++]=*s++;
}
static void ht_num(uint64_t v) {
    char digits[24]; unsigned n=0;
    do {digits[n++]=(char)('0'+v%10);v/=10;} while(v);
    while(n && ht_used<sizeof(ht_buffer)-1) ht_buffer[ht_used++]=digits[--n];
}
static void ht_field(const char *key,uint64_t v) {ht_text(key);ht_num(v);ht_text(" ");}
static void ht_flush(void) {
    DWORD written=0;
    // Single bounded write, no retry. A short write leaves an incomplete record.
    if(ht_file!=INVALID_HANDLE_VALUE) WriteFile(ht_file,ht_buffer,(DWORD)ht_used,&written,NULL);
}

static void ht_failure(const char *op,size_t count,size_t size,size_t alignment,
                       void *old_pointer,void *caller,int saved_errno,DWORD saved_error) {
    if(InterlockedCompareExchange(&ht_busy,1,0)) {InterlockedIncrement(&ht_dropped);return;}
    LONG id=InterlockedIncrement(&ht_count);
    if(id>16 || ht_file==INVALID_HANDLE_VALUE) {InterlockedIncrement(&ht_dropped);InterlockedExchange(&ht_busy,0);return;}
    LARGE_INTEGER begin,end,frequency; QueryPerformanceCounter(&begin);QueryPerformanceFrequency(&frequency);
    OsMemSnapshot snap=os_mem_snapshot_capture();
    QueryPerformanceCounter(&end);
    ht_used=0;ht_text("CPUHEAP_BEGIN version=1 ");ht_field("id=",(unsigned)id);
    ht_text("op=");ht_text(op);ht_text(" ");ht_field("pid=",GetCurrentProcessId());ht_field("tid=",GetCurrentThreadId());
    ht_field("count=",count);ht_field("size=",size);ht_field("multiply_overflow=",size && count>SIZE_MAX/size);
    ht_field("requested_bytes=",size && count>SIZE_MAX/size?0:count*size);
    ht_field("alignment=",alignment);ht_field("old_pointer=",(uintptr_t)old_pointer);ht_field("caller=",(uintptr_t)caller);
    ht_field("errno=",(unsigned)saved_errno);ht_field("last_error=",saved_error);
    ht_field("qpc_begin=",begin.QuadPart);ht_field("qpc_end=",end.QuadPart);ht_field("qpc_frequency=",frequency.QuadPart);
    ht_field("dropped=",(unsigned)InterlockedCompareExchange(&ht_dropped,0,0));ht_text("\r\n");
    ht_field("physical_valid=",snap.phys_ok);ht_field("physical_error=",snap.phys_error);
    ht_field("physical_total_bytes=",snap.physical.ullTotalPhys);ht_field("physical_available_bytes=",snap.physical.ullAvailPhys);
    ht_field("virtual_total_bytes=",snap.physical.ullTotalVirtual);ht_field("virtual_available_bytes=",snap.physical.ullAvailVirtual);ht_text("\r\n");
    ht_field("system_valid=",snap.sys_ok);ht_field("system_error=",snap.sys_error);ht_field("page_size=",snap.system.PageSize);
    ht_field("commit_total_pages=",snap.system.CommitTotal);ht_field("commit_limit_pages=",snap.system.CommitLimit);
    ht_field("commit_peak_pages=",snap.system.CommitPeak);ht_field("system_processes=",snap.system.ProcessCount);ht_text("\r\n");
    ht_field("process_valid=",snap.proc_ok);ht_field("process_error=",snap.proc_error);ht_field("private_bytes=",snap.process.PrivateUsage);
    ht_field("working_set_bytes=",snap.process.WorkingSetSize);ht_field("peak_working_set_bytes=",snap.process.PeakWorkingSetSize);
    ht_field("pagefile_bytes=",snap.process.PagefileUsage);ht_field("peak_pagefile_bytes=",snap.process.PeakPagefileUsage);ht_text("\r\n");
    // Resolve symbols offline from the matching PDB. Never use DbgHelp here.
    // RtlCaptureStackBackTrace on this ARM64 runtime returned only the recorder
    // and ntdll in a real CRT test. Walk PE unwind metadata instead of treating
    // that truncated frame-pointer chain as an allocation owner.
    void *frames[48];USHORT n=0;CONTEXT context={0};RtlCaptureContext(&context);
    while(n<48 && context.Pc) {
        DWORD64 previous=context.Pc,image_base=0,establisher=0;void *handler_data=NULL;
        frames[n++]=(void*)(uintptr_t)previous;
        PRUNTIME_FUNCTION function=RtlLookupFunctionEntry(previous,&image_base,NULL);
        if(!function)break;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER,image_base,previous,function,&context,&handler_data,&establisher,NULL);
        if(context.Pc==previous)break;
    }
    ht_field("frames=",n);ht_text("owner=requesting_call_chain pressure_owner=UNKNOWN\r\n");
    for(USHORT i=0;i<n;++i) {
        MEMORY_BASIC_INFORMATION region={0};SIZE_T valid=VirtualQuery(frames[i],&region,sizeof(region));
        ht_field("frame=",i);ht_field("pc=",(uintptr_t)frames[i]);ht_field("module_base=",valid?(uintptr_t)region.AllocationBase:0);
        ht_field("rva=",valid?(uintptr_t)frames[i]-(uintptr_t)region.AllocationBase:0);
        wchar_t path[512];DWORD len=valid?GetModuleFileNameW((HMODULE)region.AllocationBase,path,512):0;
        ht_text("module=");DWORD start=0;for(DWORD j=0;j<len;++j) if(path[j]=='\\'||path[j]=='/')start=j+1;
        if(!len)ht_text("UNKNOWN");
        for(DWORD j=start;j<len && j-start<128;++j){char c[2]={(path[j]>=32&&path[j]<127)?(char)path[j]:'?',0};ht_text(c);}
        if(len-start>128)ht_text("[TRUNCATED]");
        ht_text("\r\n");
    }
    ht_text("CPUHEAP_END ");ht_field("id=",(unsigned)id);ht_text("\r\n");ht_flush();
    InterlockedExchange(&ht_busy,0);
}

#define HT_OBSERVE(op,n,s,a,old) do { \
    if(!result && (s)!=0) { \
        DWORD saved_error=GetLastError();int saved_errno=errno; \
        ht_failure(op,n,s,a,old,__builtin_return_address(0),saved_errno,saved_error); \
        errno=saved_errno;SetLastError(saved_error); \
    } \
} while(0)
__attribute__((noinline)) void *__wrap_malloc(size_t size) {
    void *result=__real_malloc(size);HT_OBSERVE("malloc",1,size,0,NULL);return result;
}
__attribute__((noinline)) void *__wrap_calloc(size_t count,size_t size) {
    void *result=__real_calloc(count,size);if(count)HT_OBSERVE("calloc",count,size,0,NULL);return result;
}
__attribute__((noinline)) void *__wrap_realloc(void *old,size_t size) {
    void *result=__real_realloc(old,size);HT_OBSERVE("realloc",1,size,0,old);return result;
}
__attribute__((noinline)) void *__wrap__aligned_malloc(size_t size,size_t alignment) {
    void *result=__real__aligned_malloc(size,alignment);HT_OBSERVE("aligned_malloc",1,size,alignment,NULL);return result;
}
__attribute__((noinline)) void *__wrap__aligned_realloc(void *old,size_t size,size_t alignment) {
    void *result=__real__aligned_realloc(old,size,alignment);HT_OBSERVE("aligned_realloc",1,size,alignment,old);return result;
}

#ifndef CPUHEAP_TEST
__attribute__((constructor)) static void ht_start(void) {
    // Reserve no emergency heap. Open the diagnostic sink before gameplay.
    wchar_t path[32768];DWORD n=GetModuleFileNameW(NULL,path,32700);if(!n||n>=32700)return;
    const wchar_t suffix[]=L".cpuheap-";for(unsigned i=0;i<9;++i)path[n++]=suffix[i];
    wchar_t digits[16];unsigned used=0;DWORD pid=GetCurrentProcessId();
    do{digits[used++]=(wchar_t)('0'+pid%10);pid/=10;}while(pid);
    while(used)path[n++]=digits[--used];const wchar_t tail[]=L".log";for(unsigned i=0;i<5;++i)path[n++]=tail[i];
    ht_file=CreateFileW(path,GENERIC_WRITE,FILE_SHARE_READ,NULL,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
    if(ht_file==INVALID_HANDLE_VALUE)return;
    ht_used=0;ht_text("CPUHEAP_READY version=1 max_records=16 no_allocator_in_recorder=1 ");
    ht_field("exe_base=",(uintptr_t)GetModuleHandleW(NULL));ht_field("pid=",GetCurrentProcessId());ht_text("\r\n");ht_flush();
}
#endif
