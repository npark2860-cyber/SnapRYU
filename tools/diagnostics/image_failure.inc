// Diagnostic only; no allocation/retry/reclamation authority.
typedef struct { GE begin,attempt; GD*d; uint64_t attempts,failed,last_vk,base_bytes,base_calls,base_unknown,stage,nested; } IFContext;
static __thread IFContext if_ctx;
static __thread int if_dumped;
static void if_counters(GE*e){e->w[FREED_BYTES]=(uint64_t)InterlockedCompareExchange64(&free_bytes,0,0);e->w[FREE_CALLS]=(uint64_t)InterlockedCompareExchange64(&free_calls,0,0);e->w[UNKNOWN_FREES]=(uint64_t)InterlockedCompareExchange64(&unknown_frees,0,0);}
static GE if_event(unsigned kind){GE e=start(kind,if_ctx.d,NULL,0,NULL);e.w[ID]=if_ctx.begin.w[ID];e.w[31]=e.w[ID];e.w[24]=if_ctx.attempts;e.w[26]=if_ctx.stage;e.w[PHASE]=1;e.w[END]=now();e.w[22]=if_ctx.begin.w[22];e.w[23]=if_ctx.begin.w[23];e.w[27]=if_ctx.begin.w[27];if_counters(&e);return e;}
uint64_t astra_image_begin(VkDevice device,const void*owner,VkImage image,uint64_t bytes,uint32_t type,uint32_t path){
 // A nested owner does not replace the parent transaction. Explicitly mark it.
 if(if_ctx.begin.w[ID]){if_ctx.nested++;GE e=if_event(248);e.w[32]=(uintptr_t)owner;publish(&e,if_ctx.d);if(if_ctx.failed)write_record(&e);return 0;}
 memset(&if_ctx,0,sizeof(if_ctx));if_dumped=0;if_ctx.d=dev(device);if_ctx.last_vk=INT32_MAX;
 if_ctx.begin=start(240,if_ctx.d,NULL,(uintptr_t)image,__builtin_return_address(0));if_ctx.begin.w[22]=bytes;if_ctx.begin.w[23]=type;if_ctx.begin.w[27]=(uintptr_t)owner;if_ctx.begin.w[FLAGS]=path;if_ctx.begin.w[31]=if_ctx.begin.w[ID];if_counters(&if_ctx.begin);
 if_ctx.base_bytes=if_ctx.begin.w[FREED_BYTES];if_ctx.base_calls=if_ctx.begin.w[FREE_CALLS];if_ctx.base_unknown=if_ctx.begin.w[UNKNOWN_FREES];publish(&if_ctx.begin,if_ctx.d);return if_ctx.begin.w[ID];
}
void astra_image_attempt_begin(uint64_t bytes,uint32_t type){if(!if_ctx.begin.w[ID]||if_ctx.nested)return;if_ctx.stage=1;if_ctx.attempts++;if_ctx.last_vk=INT32_MAX;GE e=if_event(241);e.w[22]=bytes;e.w[23]=type;if_ctx.attempt=e;publish(&e,if_ctx.d);if(if_ctx.failed)write_record(&e);}
void astra_image_attempt_end(VkDeviceMemory memory){if(!if_ctx.begin.w[ID]||if_ctx.nested)return;GE e=if_event(242);e.w[FENCE]=(uintptr_t)memory;e.w[RESULT]=if_ctx.last_vk;e.w[FLAGS]=memory!=VK_NULL_HANDLE;publish(&e,if_ctx.d);if(if_ctx.failed)write_record(&e);}
void astra_image_reclaim(unsigned phase,uint64_t target,uint64_t reported){if(!if_ctx.begin.w[ID]||if_ctx.nested)return;if_ctx.stage=2;GE e=if_event(243);e.w[FLAGS]=phase;e.w[32]=target;e.w[33]=reported;publish(&e,if_ctx.d);if(if_ctx.failed)write_record(&e);}
static void if_alloc(GE*e,GD*d,VkResult r){
 if(!if_ctx.begin.w[ID]||if_ctx.nested)return;e->w[26]=if_ctx.stage;e->w[28]=if_ctx.begin.w[ID];e->w[24]=if_ctx.attempts;if(if_ctx.stage==1)if_ctx.last_vk=(uint64_t)(int64_t)r;
 if(r<0){if(!if_ctx.failed){if_ctx.failed=1;write_record(&if_ctx.begin);write_record(&if_ctx.attempt);}e->w[END]=now();e->w[RESULT]=(uint64_t)(int64_t)r;e->w[PHASE]=1;e->w[31]=if_ctx.begin.w[ID];if_counters(e);write_record(e);
  GE sample=*e;sample.w[ID]=if_ctx.begin.w[ID];memory_snapshot(&sample,d);
 }else if(if_ctx.failed){e->w[END]=now();e->w[RESULT]=(uint64_t)(int64_t)r;e->w[PHASE]=1;e->w[31]=if_ctx.begin.w[ID];if_counters(e);write_record(e);}
}
void astra_image_end(uint64_t token,int success){
 if(!token){if(if_ctx.nested)if_ctx.nested--;return;}if(token!=if_ctx.begin.w[ID])return;GE e=if_event(244);e.w[FLAGS]=success;e.w[RESULT]=if_ctx.last_vk;e.w[32]=if_ctx.base_bytes;e.w[33]=if_ctx.base_calls;e.w[34]=if_ctx.base_unknown;e.w[35]=if_ctx.failed;publish(&e,if_ctx.d);
 if(if_ctx.failed||!success)write_record(&e);
 if(!success){loss(&e,if_ctx.d);if_dumped=1;if(file!=INVALID_HANDLE_VALUE)FlushFileBuffers(file);}
 memset(&if_ctx,0,sizeof(if_ctx));
}
static void if_before_abort(void){
 if(if_dumped)return;
 if(if_ctx.begin.w[ID]){astra_image_end(if_ctx.begin.w[ID],0);return;}
 GD*d=NULL;unsigned active=0;for(unsigned i=0;i<8;i++)if(InterlockedCompareExchange(&gd[i].active,0,0)){d=&gd[i];active++;}if(active!=1)d=NULL;
 GE e=start(245,d,NULL,0,__builtin_return_address(0));e.w[FLAGS]=active;e.w[PHASE]=1;e.w[RESULT]=INT32_MAX;e.w[END]=now();if_counters(&e);loss(&e,d);if_dumped=1;if(file!=INVALID_HANDLE_VALUE)FlushFileBuffers(file);
}
#ifndef IMAGE_FAILURE_TEST
extern void __real_abort(void) __attribute__((noreturn));
void __wrap_abort(void){if_before_abort();__real_abort();}
#endif
