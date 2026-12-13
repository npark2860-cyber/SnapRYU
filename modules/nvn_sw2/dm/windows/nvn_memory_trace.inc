// SPDX-License-Identifier: GPL-3.0-or-later
// Included once by nvn_memory_observe.c. Fixed storage, try-lock only; logging
// happens after releasing the trace lock. Saturation means UNKNOWN, never success.
#include "nvn_memory_trace.h"
#include "dm.h"
#include <stdio.h>
enum { NT_RING=4096, NT_LIVE=16384, NT_PROBE=32, NT_LOCAL=64, NT_DEPTH=4, NT_DUMP=256 };
typedef struct {
    const char *op, *site, *allocation_site;
    uint64_t ns, tx, memory, object, bytes, generation, origin_tx, fence;
    uint64_t retired_ns, gpu_ns, cpu_ns, allocated_ns;
    uint32_t type, attempt;
    int32_t result;
} nt_event;
typedef struct { uint64_t memory, bytes, generation, tx, fence, retired_ns, epoch, allocated_ns; uint32_t type; const char *site; } nt_owner;
static struct { uint64_t fence,gpu_ns,cpu_ns; } nt_fences[NT_RING];
typedef struct {
    uint64_t id, pool, bytes, count, samples;
    unsigned attempt;
    uint32_t memory_type;
    uint64_t required_count;
    nt_event required[32]; // recovery traffic cannot overwrite the required call's stages
    nt_event events[NT_LOCAL];
    struct { const char *stage; nvnt_sample value; } sample[8];
} nt_scope;
static _Thread_local nt_scope nt_scopes[NT_DEPTH];
static _Thread_local unsigned nt_depth;
static atomic_flag nt_lock=ATOMIC_FLAG_INIT;
static _Atomic uint64_t nt_ids, nt_dropped, nt_owner_lost, nt_loss_epoch;
static _Atomic unsigned nt_dumped;
static uint64_t nt_count, nt_generation;
static nt_event nt_ring[NT_RING], nt_dump[NT_DUMP];
static nt_owner nt_owners[NT_LIVE];
static struct {uint64_t address,successes;} nt_s48_ranges[512];
static inline int nt_enabled(void) {
    static int v = -1;
    if (v < 0) v = dm_env_bool("DM_VK_MEM_TRACE", dm_mem_diag_on());
    return v;
}
static nt_scope *nt_current(void) { return nt_depth && nt_depth<=NT_DEPTH ? &nt_scopes[nt_depth-1] : NULL; }
static void nt_local(nt_scope *s,nt_event e) {
    if(!s)return;
    s->events[s->count++%NT_LOCAL]=e;
    if(!strcmp(e.site,"pool_shadow_allocate") || !strcmp(e.site,"s48_mem"))
        s->required[s->required_count++%32]=e;
}
uint64_t nvnt_begin(uint64_t pool,uint64_t bytes) {
    if (!nt_enabled()) return 0;
    if (++nt_depth>NT_DEPTH) { atomic_fetch_add(&nt_dropped,1); return 0; }
    nt_scope *s=nt_current(); memset(s,0,sizeof *s);
    s->id=atomic_fetch_add(&nt_ids,1)+1;s->pool=pool;s->bytes=bytes;
    s->memory_type=UINT32_MAX;
    return s->id;
}
void nvnt_end(uint64_t id) {
    if (!nt_enabled()) return;
    nt_scope *s=nt_current();
    if (!nt_depth || (s && s->id!=id)) { atomic_fetch_add(&nt_dropped,1); return; }
    --nt_depth;
}
void nvnt_attempt(unsigned n) { if (!nt_enabled()) return; nt_scope *s=nt_current(); if(s)s->attempt=n; }
void nvnt_snapshot(const char *stage,nvnt_sampler sample) {
    if (!nt_enabled()) return;
    nt_scope *s=nt_current();if(!s)return;
    if(s->samples>=8){atomic_fetch_add(&nt_dropped,1);return;}
    unsigned n=(unsigned)s->samples++;s->sample[n].stage=stage;
    nvnt_sample *v=&s->sample[n].value;v->memory_type=s->memory_type;v->heap=UINT32_MAX;
    v->begin_ns=now_ns();sample(v);v->end_ns=now_ns();
}
static nt_owner *nt_find(uint64_t memory,int create) {
    if(!memory)return NULL;
    unsigned h=(unsigned)((memory>>4)^(memory>>20))&(NT_LIVE-1);
    nt_owner *empty=NULL;
    for(unsigned i=0;i<NT_PROBE;i++) {
        nt_owner *p=&nt_owners[(h+i)&(NT_LIVE-1)];
        if(p->memory==memory)return p;
        if(!p->memory&&!empty)empty=p;
    }
    if(create&&!empty)atomic_fetch_add(&nt_owner_lost,1);
    return create?empty:NULL;
}
void nvnt_event(const char *op,const char *site,int32_t result,
                uint64_t memory,uint64_t object,uint64_t bytes,uint32_t type) {
    if (!nt_enabled()) return;
    nt_scope *s=nt_current();
    if(s&&type!=UINT32_MAX)s->memory_type=type;
    nt_event e={.op=op,.site=site,.ns=now_ns(),.tx=s?s->id:0,.memory=memory,
        .object=object,.bytes=bytes,.type=type,.result=result,.attempt=s?s->attempt:0};
    if(atomic_flag_test_and_set_explicit(&nt_lock,memory_order_acquire)) {
        atomic_fetch_add(&nt_dropped,1);
        atomic_fetch_add(&nt_loss_epoch,1); // never trust stale handle provenance after a missed mutation
        nt_local(s,e);
        return;
    }
    if(!strcmp(op,"gpu_completed")||!strcmp(op,"cpu_completed")) {
        unsigned k=(unsigned)(object%NT_RING);
        if(nt_fences[k].fence!=object){nt_fences[k].fence=object;nt_fences[k].gpu_ns=nt_fences[k].cpu_ns=0;}
        if(!strcmp(op,"gpu_completed")){if(!nt_fences[k].gpu_ns)nt_fences[k].gpu_ns=e.ns;}
        else if(!nt_fences[k].cpu_ns)nt_fences[k].cpu_ns=e.ns;
    }
    nt_owner *p=nt_find(memory,!strcmp(op,"allocate")&&result==0);
    if(p&&!strcmp(op,"allocate")&&result==0) {
        *p=(nt_owner){.memory=memory,.bytes=bytes,.generation=++nt_generation,.tx=e.tx,.type=type,.epoch=atomic_load(&nt_loss_epoch),.allocated_ns=e.ns,.site=site};
    }
    if(p && p->epoch==atomic_load(&nt_loss_epoch)) {
        e.generation=p->generation;e.origin_tx=p->tx;e.fence=p->fence;
        e.allocation_site=p->site;e.allocated_ns=p->allocated_ns;
        if(!bytes)e.bytes=p->bytes;
        if(type==UINT32_MAX)e.type=p->type;
        if(!strcmp(op,"retire")){p->fence=object;e.fence=object;p->retired_ns=e.ns;}
        if(!strcmp(op,"retire_fence")){p->fence=object;e.fence=object;}
        e.retired_ns=p->retired_ns;
        if(p->fence && nt_fences[p->fence%NT_RING].fence==p->fence) {
            e.gpu_ns=nt_fences[p->fence%NT_RING].gpu_ns;e.cpu_ns=nt_fences[p->fence%NT_RING].cpu_ns;
        }
    }
    if(p&&!strcmp(op,"free_completed"))memset(p,0,sizeof *p);
    nt_ring[nt_count++%NT_RING]=e;
    atomic_flag_clear_explicit(&nt_lock,memory_order_release);
    nt_local(s,e);
}
void nvnt_retire(uint64_t memory,uint64_t fence) { if (nt_enabled()) nvnt_event("retire","df_add",0,memory,fence,0,UINT32_MAX); }
void nvnt_complete(const char *phase,uint64_t fence) { if (nt_enabled()) nvnt_event(phase,"completion_main",0,0,fence,0,UINT32_MAX); }
void nvnt_s48(uint64_t address,uint64_t bytes,int32_t result,uint64_t refaults,int cached) {
    if (!nt_enabled()) return;
    uint64_t successes=UINT64_MAX;
    if(!atomic_flag_test_and_set_explicit(&nt_lock,memory_order_acquire)) {
        unsigned h=(unsigned)((address>>16)^(address>>28))&511;
        for(unsigned i=0;i<32;i++) {
            unsigned k=(h+i)&511;
            if(!nt_s48_ranges[k].address || nt_s48_ranges[k].address==address) {
                nt_s48_ranges[k].address=address;
                if(!cached&&result==0)nt_s48_ranges[k].successes++;
                successes=nt_s48_ranges[k].successes;break;
            }
        }
        atomic_flag_clear_explicit(&nt_lock,memory_order_release);
    }
    if(successes==UINT64_MAX)atomic_fetch_add(&nt_owner_lost,1);
    nvnt_event(cached?"s48_cached_failure":"s48_import","s48_mem",result,0,address,bytes,UINT32_MAX);
    nvnt_event("s48_refault_count","s48_mem",0,0,address,refaults,UINT32_MAX);
    nvnt_event("s48_successful_imports","s48_mem",0,0,address,successes,UINT32_MAX);
}
static void nt_print(nvnt_logger log,uint64_t tx,const char *scope,const nt_event *e) {
    char b[640];
    snprintf(b,sizeof b,"NVNT tx=%llu scope=%s ns=%llu event_tx=%llu attempt=%u op=%s site=%s result=%d owner=native memory=%llx generation=%llu origin_tx=%llu object=%llx bytes=%llu type=%u fence=%llu retired_ns=%llu gpu_ns=%llu cpu_ns=%llu allocated_ns=%llu allocation_site=%s",
        (unsigned long long)tx,scope,(unsigned long long)e->ns,(unsigned long long)e->tx,e->attempt,
        e->op,e->site,e->result,(unsigned long long)e->memory,(unsigned long long)e->generation,
        (unsigned long long)e->origin_tx,(unsigned long long)e->object,(unsigned long long)e->bytes,e->type,(unsigned long long)e->fence,
        (unsigned long long)e->retired_ns,(unsigned long long)e->gpu_ns,(unsigned long long)e->cpu_ns,
        (unsigned long long)e->allocated_ns,e->allocation_site?e->allocation_site:"UNKNOWN");
    log(b);
}
static void nt_failure(nt_scope *s,int32_t result,nvnt_logger log,const nvnt_submit *submission) {
    if(!s||!log)return;
    unsigned expected=0;if(!atomic_compare_exchange_strong(&nt_dumped,&expected,1))return;
    unsigned n=0;uint64_t total=0;int captured=0;
    if(!atomic_flag_test_and_set_explicit(&nt_lock,memory_order_acquire)) {
        total=nt_count;n=total<NT_DUMP?(unsigned)total:NT_DUMP;
        for(unsigned i=0;i<n;i++)nt_dump[i]=nt_ring[(total-n+i)%NT_RING];
        captured=1;atomic_flag_clear_explicit(&nt_lock,memory_order_release);
    }
    char b[640];
    if(submission) {
        const nvnt_submit *v=submission;
        snprintf(b,sizeof b,"NVNT tx=%llu trigger=queue_submit_part result=%d parent_tx=%llu sub=%llu frame=%llu part=%u accepted_parts=%u accepted_last=%u sent_last=%u command_buffers=%u main_cb=%llx upload_cb=%llx submitted_fence=%llu gpu_observed=%llu cpu_completed=%llu; accepted is not completed",
            (unsigned long long)s->id,result,(unsigned long long)v->parent_tx,
            (unsigned long long)v->submission,(unsigned long long)v->frame,v->part,v->accepted_parts,v->accepted_last,v->sent_last,v->command_buffers,
            (unsigned long long)v->main_cb,(unsigned long long)v->upload_cb,(unsigned long long)v->submitted_fence,
            (unsigned long long)v->gpu_observed,(unsigned long long)v->cpu_completed);log(b);
    }
    snprintf(b,sizeof b,"NVNT tx=%llu terminal=%d pool=%llx request=%llu owner=native local_total=%llu history_total=%llu history_captured=%d history_omitted=%llu contention_drops=%llu owner_table_drops=%llu; missing evidence is UNKNOWN; history is context, not attributed reclaim",
        (unsigned long long)s->id,result,(unsigned long long)s->pool,(unsigned long long)s->bytes,
        (unsigned long long)s->count,(unsigned long long)total,captured,(unsigned long long)(total-n),
        (unsigned long long)atomic_load(&nt_dropped),(unsigned long long)atomic_load(&nt_owner_lost));log(b);
    for(unsigned i=0;i<n;i++)nt_print(log,s->id,"history",&nt_dump[i]);
    uint64_t start=s->count>NT_LOCAL?s->count-NT_LOCAL:0;
    for(uint64_t i=start;i<s->count;i++)nt_print(log,s->id,"transaction",&s->events[i%NT_LOCAL]);
    start=s->required_count>32?s->required_count-32:0;
    snprintf(b,sizeof b,"NVNT tx=%llu required_total=%llu required_omitted=%llu local_omitted=%llu",
        (unsigned long long)s->id,(unsigned long long)s->required_count,(unsigned long long)start,
        (unsigned long long)(s->count>NT_LOCAL?s->count-NT_LOCAL:0));log(b);
    for(uint64_t i=start;i<s->required_count;i++)nt_print(log,s->id,"required",&s->required[i%32]);
    for(unsigned i=0;i<s->samples;i++) {
        nvnt_sample *v=&s->sample[i].value;
        snprintf(b,sizeof b,"NVNT tx=%llu sample=%u stage=%s begin_ns=%llu end_ns=%llu valid=%llu usage=%llu budget=%llu physical_total=%llu physical_available=%llu process_commit_available=%llu system_commit=%llu system_commit_limit=%llu process_private=%llu type=%u heap=%u",
            (unsigned long long)s->id,i,s->sample[i].stage,(unsigned long long)v->begin_ns,(unsigned long long)v->end_ns,
            (unsigned long long)v->valid,(unsigned long long)v->usage,(unsigned long long)v->budget,
            (unsigned long long)v->physical_total,(unsigned long long)v->physical_available,(unsigned long long)v->process_commit_available,
            (unsigned long long)v->system_commit,(unsigned long long)v->system_commit_limit,(unsigned long long)v->process_private,v->memory_type,v->heap);log(b);
    }
}
void nvnt_failure(int32_t result,nvnt_logger log) { if (nt_enabled()) nt_failure(nt_current(),result,log,NULL); }
void nvnt_submission_failure(int32_t result,const nvnt_submit *submission,nvnt_sampler sample,nvnt_logger log) {
    if(!nt_enabled() || result==0 || !submission || !sample || !log || atomic_load(&nt_dumped))return;
    // Queue submission normally has no active pool transaction. Use a separate
    // bounded scope even when TLS nesting is exhausted; leave any parent intact.
    static _Thread_local nt_scope failure;
    memset(&failure,0,sizeof failure);
    failure.id=atomic_fetch_add(&nt_ids,1)+1;failure.memory_type=UINT32_MAX;
    nvnt_submit context=*submission;
    nt_scope *parent=nt_current();context.parent_tx=parent?parent->id:0;
    nt_local(&failure,(nt_event){.op="queue_submit_part",.site="vkQueueSubmit(part)",.ns=now_ns(),
        .tx=failure.id,.object=context.main_cb,.type=UINT32_MAX,.result=result});
    failure.samples=1;failure.sample[0].stage="after_queue_submit_error";
    nvnt_sample *v=&failure.sample[0].value;v->memory_type=v->heap=UINT32_MAX;
    v->begin_ns=now_ns();sample(v);v->end_ns=now_ns();
    nt_failure(&failure,result,log,&context);
}
