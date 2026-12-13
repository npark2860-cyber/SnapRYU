// Diagnostic link only. No heap allocation, waits, retries, or policy decisions.
// All metadata is advisory: gaps invalidate lifetime conclusions.
#define SL_OBJECTS 32768
#define SL_GROUPS 512
#define SL_REFS 128
#define SL_EVENTS 4096
#define SL_SPARSE 2048
enum { SL_MEMORY=1,SL_BUFFER,SL_IMAGE,SL_VIEW,SL_BUFFERVIEW,SL_CB,SL_SET,SL_FB };
typedef struct { uint64_t h,gen,kind; } SLRef;
typedef struct { uint64_t h,d,kind,gen,alive,parent,parent_gen,size,aux,mem,memgen,offset,created,ended,epoch; } SLObj;
typedef struct { uint64_t h,d,kind,revision,pool,overflow,count; SLRef refs[SL_REFS]; } SLGroup;
typedef struct { uint64_t w[32]; } SLE;
static SLObj sl_objects[SL_OBJECTS];
static SLGroup sl_groups[SL_GROUPS];
static SLE sl_events[SL_EVENTS],sl_sparse_events[SL_SPARSE],sl_copy[SL_EVENTS+SL_SPARSE];
static volatile LONG sl_lock;
static volatile LONG64 sl_gaps;
static uint64_t sl_gen,sl_count,sl_spcount;
static int sl_resolve_budget;
static int sl_enter(void){if(InterlockedCompareExchange(&sl_lock,1,0)){InterlockedIncrement64(&sl_gaps);return 0;}return 1;}
static void sl_leave(void){InterlockedExchange(&sl_lock,0);}
static uint64_t sl_gap(void){return (uint64_t)InterlockedCompareExchange64(&sl_gaps,0,0);}
static SLObj *sl_obj(uint64_t d,uint64_t k,uint64_t h,int create){
  if(!h)return NULL;unsigned at=(unsigned)((h>>4)^(d>>4)^k)%SL_OBJECTS;SLObj *empty=NULL,*retired=NULL;
  for(unsigned i=0;i<64;i++){SLObj *o=&sl_objects[(at+i)%SL_OBJECTS];if(o->h==h&&o->d==d&&o->kind==k)return o;if(!o->h&&!empty)empty=o;if(o->h&&!o->alive&&(!retired||o->ended<retired->ended))retired=o;}
  if(!empty)empty=retired;
  if(create&&!empty)InterlockedIncrement64(&sl_gaps);return create?empty:NULL;
}
static SLGroup *sl_group(uint64_t h,uint64_t k,int create){
  unsigned at=(unsigned)(h>>4)%SL_GROUPS;SLGroup *empty=NULL;
  for(unsigned i=0;i<SL_GROUPS;i++){SLGroup *g=&sl_groups[(at+i)%SL_GROUPS];if(g->h==h&&g->kind==k)return g;if(!g->h&&!empty)empty=g;}
  if(create&&!empty)InterlockedIncrement64(&sl_gaps);return create?empty:NULL;
}
// SLE: kind,id,qpc,device,handle,object kind,generation,gaps; payload 8..31.
static SLE sl_event(uint64_t kind,uint64_t id,uint64_t d,uint64_t h,uint64_t k){
 SLE e={{kind,id,now(),d,h,k,0,sl_gap()}};SLObj *o=sl_obj(d,k,h,0);if(o)e.w[6]=o->gen;return e;
}
static void sl_put(SLE e,int sparse){if(sparse)sl_sparse_events[sl_spcount++%SL_SPARSE]=e;else sl_events[sl_count++%SL_EVENTS]=e;}
static void sl_create(GD*d,uint64_t k,uint64_t h,uint64_t id,uint64_t size,uint64_t aux,uint64_t parent,uint64_t pk){
 if(!sl_enter())return;uint64_t dv=d?(uintptr_t)d->device:0;SLObj *o=sl_obj(dv,k,h,1);
 if(o){SLObj *p=sl_obj(dv,pk,parent,0);*o=(SLObj){.h=h,.d=dv,.kind=k,.gen=++sl_gen,.alive=1,.size=size,.aux=aux,.parent=parent,.parent_gen=p?p->gen:0,.created=now(),.epoch=sl_gap()};
 SLE e=sl_event(210,id,dv,h,k);e.w[8]=size;e.w[9]=aux;e.w[10]=parent;e.w[11]=o->parent_gen;sl_put(e,0);}sl_leave();
}
static void sl_destroy(GD*d,uint64_t k,uint64_t h,uint64_t id){
 if(!h||!sl_enter())return;uint64_t dv=d?(uintptr_t)d->device:0;SLObj *o=sl_obj(dv,k,h,0);if(o){o->alive=0;o->ended=now();}
 SLE e=sl_event(211,id,dv,h,k);e.w[8]=o?o->size:0;sl_put(e,0);sl_leave();
}
static uint64_t sl_capture(GD*d,uint64_t k,uint64_t h){uint64_t gen=0;if(sl_enter()){SLObj*o=sl_obj(d?(uintptr_t)d->device:0,k,h,0);if(o)gen=o->gen;sl_leave();}return gen;}
static void sl_destroy_expected(GD*d,uint64_t k,uint64_t h,uint64_t id,uint64_t expected){
 if(!h||!sl_enter())return;uint64_t dv=d?(uintptr_t)d->device:0;SLObj*o=sl_obj(dv,k,h,0);
 if(o&&expected&&o->gen==expected){o->alive=0;o->ended=now();}else InterlockedIncrement64(&sl_gaps);
 SLE e=sl_event(211,id,dv,h,k);e.w[8]=o&&o->gen==expected?o->size:0;e.w[9]=expected;sl_put(e,0);sl_leave();
}
static void sl_group_new(GD*d,uint64_t h,uint64_t k,uint64_t pool){
 sl_create(d,k,h,0,0,0,0,0);if(!sl_enter())return;SLGroup*g=sl_group(h,k,1);if(g)*g=(SLGroup){.h=h,.d=d?(uintptr_t)d->device:0,.kind=k,.pool=pool,.revision=++sl_gen};sl_leave();
}
static GD *sl_cbdev(VkCommandBuffer cb){GD*d=NULL;if(sl_enter()){SLGroup*g=sl_group((uintptr_t)cb,SL_CB,0);if(g)d=dev((VkDevice)(uintptr_t)g->d);sl_leave();}return d;}
static void sl_add_locked(SLGroup*g,uint64_t h,uint64_t k){
 if(!g||!h)return;SLObj *o=sl_obj(g->d,k,h,0);uint64_t gen=o?o->gen:0;
 for(uint64_t i=0;i<g->count;i++)if(g->refs[i].h==h&&g->refs[i].kind==k&&g->refs[i].gen==gen)return;
 if(g->count<SL_REFS)g->refs[g->count++]=(SLRef){h,gen,k};else g->overflow++;
}
static void sl_ref(uint64_t group,uint64_t gk,uint64_t h,uint64_t k){if(!sl_enter())return;SLGroup*g=sl_group(group,gk,0);if(g)sl_add_locked(g,h,k);else InterlockedIncrement64(&sl_gaps);sl_leave();}
static void sl_reset(uint64_t h,uint64_t k){if(!sl_enter())return;SLGroup*g=sl_group(h,k,0);if(g){g->count=g->overflow=0;g->revision=++sl_gen;}else InterlockedIncrement64(&sl_gaps);sl_leave();}
static void sl_pool(GD*d,uint64_t pool,uint64_t k,int release){
 if(!sl_enter())return;for(unsigned i=0;i<SL_GROUPS;i++){SLGroup*g=&sl_groups[i];if(g->h&&g->d==(d?(uintptr_t)d->device:0)&&g->pool==pool&&g->kind==k){SLObj*o=sl_obj(g->d,k,g->h,0);if(o&&release){o->alive=0;o->ended=now();}g->revision=++sl_gen;g->count=g->overflow=0;if(release)g->h=0;}}sl_leave();
}
static void sl_remove_group(GD*d,uint64_t h,uint64_t k){sl_destroy(d,k,h,0);if(sl_enter()){SLGroup*g=sl_group(h,k,0);if(g)g->h=0;sl_leave();}}
static void sl_bound(GD*d,uint64_t h,uint64_t k,VkDeviceMemory m,VkDeviceSize offset,VkResult r){
 if(!sl_enter())return;uint64_t dv=d?(uintptr_t)d->device:0;SLObj*o=sl_obj(dv,k,h,0),*mem=sl_obj(dv,SL_MEMORY,(uintptr_t)m,0);
 if(o&&r==VK_SUCCESS){o->mem=(uintptr_t)m;o->memgen=mem?mem->gen:0;o->offset=offset;}
 SLE e=sl_event(212,0,dv,h,k);e.w[8]=(uintptr_t)m;e.w[9]=mem?mem->gen:0;e.w[10]=offset;e.w[11]=(uint64_t)(int64_t)r;sl_put(e,0);sl_leave();
}
static void sl_require(GD*d,uint64_t h,uint64_t k,const VkMemoryRequirements*r){if(!sl_enter())return;uint64_t dv=d?(uintptr_t)d->device:0;SLE e=sl_event(213,0,dv,h,k);e.w[8]=r->size;e.w[9]=r->alignment;e.w[10]=r->memoryTypeBits;sl_put(e,0);sl_leave();}
static void sl_object_record(uint64_t id,SLObj*o,uint64_t expected){
 SLE e=sl_event(221,id,o->d,o->h,o->kind);e.w[8]=expected;e.w[9]=o->alive;e.w[10]=o->parent;e.w[11]=o->parent_gen;e.w[12]=o->mem;e.w[13]=o->memgen;e.w[14]=o->offset;e.w[15]=o->size;e.w[16]=o->aux;e.w[17]=o->created;e.w[18]=o->ended;e.w[19]=o->epoch;sl_put(e,0);
}
static void sl_resolve(uint64_t id,uint64_t d,SLRef ref,unsigned depth){
 if(depth>3||sl_resolve_budget<=0)return;sl_resolve_budget--;SLObj*o=sl_obj(d,ref.kind,ref.h,0);if(!o){SLE e=sl_event(222,id,d,ref.h,ref.kind);e.w[8]=ref.gen;sl_put(e,0);return;}
 sl_object_record(id,o,ref.gen);
 if(o->mem)sl_resolve(id,d,(SLRef){o->mem,o->memgen,SL_MEMORY},depth+1);
 if(o->parent)sl_resolve(id,d,(SLRef){o->parent,o->parent_gen,o->kind==SL_VIEW?SL_IMAGE:SL_BUFFER},depth+1);
 if(ref.kind==SL_SET||ref.kind==SL_FB||ref.kind==SL_CB){SLGroup*g=sl_group(ref.h,ref.kind,0);if(g){SLE e=sl_event(223,id,d,ref.h,ref.kind);e.w[8]=g->revision;e.w[9]=g->count;e.w[10]=g->overflow;sl_put(e,0);for(uint64_t i=0;i<g->count;i++)sl_resolve(id,d,g->refs[i],depth+1);}}
}
static void sl_submit(GE*e,VkCommandBuffer cb,unsigned group){
 if(!sl_enter())return;SLGroup*g=sl_group((uintptr_t)cb,SL_CB,0);SLE x=sl_event(220,e->w[ID],e->w[DEVICE],(uintptr_t)cb,SL_CB);x.w[8]=g?g->revision:0;x.w[9]=g?g->count:0;x.w[10]=g?g->overflow:0;x.w[11]=group;x.w[12]=g!=NULL;sl_put(x,0);
 sl_resolve_budget=512;if(g)for(uint64_t i=0;i<g->count;i++)sl_resolve(e->w[ID],g->d,g->refs[i],0);
 x.w[0]=224;x.w[13]=(uint64_t)sl_resolve_budget;x.w[14]=sl_resolve_budget==0;sl_put(x,0);sl_leave();
}
static void sl_sparse_memory(SLE*e,uint64_t d,VkDeviceMemory m,uint64_t offset,uint64_t size){
 SLObj*o=sl_obj(d,SL_MEMORY,(uintptr_t)m,0);e->w[14]=(uintptr_t)m;e->w[15]=o?o->gen:0;e->w[16]=offset;e->w[17]=o?o->size:0;e->w[18]=o?o->alive:0;e->w[19]=o?o->epoch:0;
 // 0=unbind,1=unknown,2=known in bounds,3=known out of bounds (linear only).
 e->w[20]=!m?0:(!o||o->epoch!=sl_gap()?1:(!size?1:(offset>o->size||size>o->size-offset?3:2)));
}
static void sl_sparse(GE*root,uint32_t n,const VkBindSparseInfo*s){
 if(!sl_enter())return;uint64_t total=0,kept=0;
 for(uint32_t i=0;i<n;i++){
  for(unsigned type=0;type<3;type++){
   uint32_t count=type==0?s[i].bufferBindCount:type==1?s[i].imageOpaqueBindCount:s[i].imageBindCount;
   for(uint32_t j=0;j<count;j++){
    uint64_t h=type==0?(uintptr_t)s[i].pBufferBinds[j].buffer:type==1?(uintptr_t)s[i].pImageOpaqueBinds[j].image:(uintptr_t)s[i].pImageBinds[j].image;
    uint32_t bc=type==0?s[i].pBufferBinds[j].bindCount:type==1?s[i].pImageOpaqueBinds[j].bindCount:s[i].pImageBinds[j].bindCount;
    for(uint32_t k=0;k<bc;k++){total++;if(kept>=SL_SPARSE-1)continue;kept++;SLE e=sl_event(230+type,root->w[ID],root->w[DEVICE],h,type==0?SL_BUFFER:SL_IMAGE);e.w[8]=i;e.w[9]=j;e.w[10]=k;
     if(type<2){const VkSparseMemoryBind*b=type==0?&s[i].pBufferBinds[j].pBinds[k]:&s[i].pImageOpaqueBinds[j].pBinds[k];e.w[11]=b->resourceOffset;e.w[12]=b->size;e.w[13]=b->flags;sl_sparse_memory(&e,root->w[DEVICE],b->memory,b->memoryOffset,b->size);}
     else{const VkSparseImageMemoryBind*b=&s[i].pImageBinds[j].pBinds[k];e.w[11]=b->subresource.aspectMask;e.w[12]=b->subresource.mipLevel;e.w[13]=b->flags;sl_sparse_memory(&e,root->w[DEVICE],b->memory,b->memoryOffset,0);e.w[21]=b->subresource.arrayLayer;e.w[22]=(uint64_t)(int64_t)b->offset.x;e.w[23]=(uint64_t)(int64_t)b->offset.y;e.w[24]=(uint64_t)(int64_t)b->offset.z;e.w[25]=b->extent.width;e.w[26]=b->extent.height;e.w[27]=b->extent.depth;}
     sl_put(e,1);
    }
   }
  }
 }
 SLE e=sl_event(233,root->w[ID],root->w[DEVICE],0,0);e.w[8]=total;e.w[9]=kept;e.w[10]=n;e.w[11]=root->w[FENCE];sl_put(e,1);sl_leave();
}
static void sl_write(SLE*s,uint64_t root){GE e={0};e.w[VERSION]=1;e.w[KIND]=s->w[0];e.w[ID]=s->w[1];e.w[BEGIN]=s->w[2];e.w[DEVICE]=s->w[3];e.w[31]=root;memcpy(e.w+32,s->w,sizeof(*s));write_record(&e);}
static void sl_dump(GE*root){
 uint64_t n=0,sp=0,count=0,scount=0,gap=sl_gap();int ok=sl_enter();if(ok){count=sl_count;scount=sl_spcount;n=count<SL_EVENTS?count:SL_EVENTS;sp=scount<SL_SPARSE?scount:SL_SPARSE;for(uint64_t i=0;i<n;i++)sl_copy[i]=sl_events[(count-n+i)%SL_EVENTS];for(uint64_t i=0;i<sp;i++)sl_copy[n+i]=sl_sparse_events[(scount-sp+i)%SL_SPARSE];sl_leave();}
 GE e={0};e.w[VERSION]=1;e.w[KIND]=209;e.w[ID]=root->w[ID];e.w[31]=root->w[ID];e.w[32]=ok;e.w[33]=gap;e.w[34]=count;e.w[35]=n;e.w[36]=scount;e.w[37]=sp;e.w[38]=sl_gap();write_record(&e);for(uint64_t i=0;i<n+sp;i++)sl_write(&sl_copy[i],root->w[ID]);
}
static __attribute__((unused)) void sl_ready(void){GE e={0};e.w[VERSION]=1;e.w[KIND]=208;e.w[32]=sizeof(sl_objects)+sizeof(sl_groups)+sizeof(sl_events)+sizeof(sl_sparse_events)+sizeof(sl_copy);e.w[33]=SL_OBJECTS;e.w[34]=SL_GROUPS;e.w[35]=SL_REFS;e.w[36]=SL_EVENTS;e.w[37]=SL_SPARSE;write_record(&e);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkCreateBuffer(VkDevice v,const VkBufferCreateInfo*p,const VkAllocationCallbacks*a,VkBuffer*h){GD*d=dev(v);
VkResult result=((PFN_vkCreateBuffer)raw(d,"vkCreateBuffer"))(v,p,a,h);if(result==VK_SUCCESS)sl_create(d,SL_BUFFER,(uintptr_t)*h,0,p->size,p->usage,0,0);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyBuffer(VkDevice v,VkBuffer h,const VkAllocationCallbacks*a){GD*d=dev(v);uint64_t expected=sl_capture(d,SL_BUFFER,(uintptr_t)h);
((PFN_vkDestroyBuffer)raw(d,"vkDestroyBuffer"))(v,h,a);sl_destroy_expected(d,SL_BUFFER,(uintptr_t)h,0,expected);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkCreateImage(VkDevice v,const VkImageCreateInfo*p,const VkAllocationCallbacks*a,VkImage*h){GD*d=dev(v);
VkResult result=((PFN_vkCreateImage)raw(d,"vkCreateImage"))(v,p,a,h);if(result==VK_SUCCESS){sl_create(d,SL_IMAGE,(uintptr_t)*h,0,((uint64_t)p->extent.width<<32)|p->extent.height,p->flags,0,0);if(sl_enter()){SLE e=sl_event(215,0,(uintptr_t)v,(uintptr_t)*h,SL_IMAGE);e.w[8]=p->flags;e.w[9]=p->format;e.w[10]=p->extent.width;e.w[11]=p->extent.height;e.w[12]=p->extent.depth;e.w[13]=p->mipLevels;e.w[14]=p->arrayLayers;e.w[15]=p->samples;e.w[16]=p->tiling;e.w[17]=p->usage;e.w[18]=p->sharingMode;e.w[19]=p->initialLayout;sl_put(e,1);sl_leave();}}return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyImage(VkDevice v,VkImage h,const VkAllocationCallbacks*a){GD*d=dev(v);uint64_t expected=sl_capture(d,SL_IMAGE,(uintptr_t)h);
((PFN_vkDestroyImage)raw(d,"vkDestroyImage"))(v,h,a);sl_destroy_expected(d,SL_IMAGE,(uintptr_t)h,0,expected);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkCreateImageView(VkDevice v,const VkImageViewCreateInfo*p,const VkAllocationCallbacks*a,VkImageView*h){GD*d=dev(v);
VkResult result=((PFN_vkCreateImageView)raw(d,"vkCreateImageView"))(v,p,a,h);if(result==VK_SUCCESS)sl_create(d,SL_VIEW,(uintptr_t)*h,0,p->subresourceRange.baseMipLevel,p->subresourceRange.layerCount,(uintptr_t)p->image,SL_IMAGE);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyImageView(VkDevice v,VkImageView h,const VkAllocationCallbacks*a){GD*d=dev(v);uint64_t expected=sl_capture(d,SL_VIEW,(uintptr_t)h);
((PFN_vkDestroyImageView)raw(d,"vkDestroyImageView"))(v,h,a);sl_destroy_expected(d,SL_VIEW,(uintptr_t)h,0,expected);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkCreateBufferView(VkDevice v,const VkBufferViewCreateInfo*p,const VkAllocationCallbacks*a,VkBufferView*h){GD*d=dev(v);
VkResult result=((PFN_vkCreateBufferView)raw(d,"vkCreateBufferView"))(v,p,a,h);if(result==VK_SUCCESS)sl_create(d,SL_BUFFERVIEW,(uintptr_t)*h,0,p->range,p->offset,(uintptr_t)p->buffer,SL_BUFFER);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyBufferView(VkDevice v,VkBufferView h,const VkAllocationCallbacks*a){GD*d=dev(v);uint64_t expected=sl_capture(d,SL_BUFFERVIEW,(uintptr_t)h);
((PFN_vkDestroyBufferView)raw(d,"vkDestroyBufferView"))(v,h,a);sl_destroy_expected(d,SL_BUFFERVIEW,(uintptr_t)h,0,expected);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkBindBufferMemory(VkDevice v,VkBuffer h,VkDeviceMemory m,VkDeviceSize offset){GD*d=dev(v);
VkResult result=((PFN_vkBindBufferMemory)raw(d,"vkBindBufferMemory"))(v,h,m,offset);sl_bound(d,(uintptr_t)h,SL_BUFFER,m,offset,result);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkGetBufferMemoryRequirements(VkDevice v,VkBuffer h,VkMemoryRequirements*r){GD*d=dev(v);
((PFN_vkGetBufferMemoryRequirements)raw(d,"vkGetBufferMemoryRequirements"))(v,h,r);sl_require(d,(uintptr_t)h,SL_BUFFER,r);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkBindBufferMemory2(VkDevice v,uint32_t n,const VkBindBufferMemoryInfo*p){GD*d=dev(v);
VkResult result=((PFN_vkBindBufferMemory2)raw(d,"vkBindBufferMemory2"))(v,n,p);for(uint32_t i=0;i<n;i++)sl_bound(d,(uintptr_t)p[i].buffer,SL_BUFFER,p[i].memory,p[i].memoryOffset,result);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkBindImageMemory(VkDevice v,VkImage h,VkDeviceMemory m,VkDeviceSize offset){GD*d=dev(v);
VkResult result=((PFN_vkBindImageMemory)raw(d,"vkBindImageMemory"))(v,h,m,offset);sl_bound(d,(uintptr_t)h,SL_IMAGE,m,offset,result);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkGetImageMemoryRequirements(VkDevice v,VkImage h,VkMemoryRequirements*r){GD*d=dev(v);
((PFN_vkGetImageMemoryRequirements)raw(d,"vkGetImageMemoryRequirements"))(v,h,r);sl_require(d,(uintptr_t)h,SL_IMAGE,r);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkBindImageMemory2(VkDevice v,uint32_t n,const VkBindImageMemoryInfo*p){GD*d=dev(v);
VkResult result=((PFN_vkBindImageMemory2)raw(d,"vkBindImageMemory2"))(v,n,p);for(uint32_t i=0;i<n;i++)sl_bound(d,(uintptr_t)p[i].image,SL_IMAGE,p[i].memory,p[i].memoryOffset,result);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkAllocateCommandBuffers(VkDevice v,const VkCommandBufferAllocateInfo*p,VkCommandBuffer*h){GD*d=dev(v);
VkResult result=((PFN_vkAllocateCommandBuffers)raw(d,"vkAllocateCommandBuffers"))(v,p,h);if(result==VK_SUCCESS)for(uint32_t i=0;i<p->commandBufferCount;i++)sl_group_new(d,(uintptr_t)h[i],SL_CB,(uintptr_t)p->commandPool);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkFreeCommandBuffers(VkDevice v,VkCommandPool pool,uint32_t n,const VkCommandBuffer*h){GD*d=dev(v);
((PFN_vkFreeCommandBuffers)raw(d,"vkFreeCommandBuffers"))(v,pool,n,h);for(uint32_t i=0;i<n;i++)sl_remove_group(d,(uintptr_t)h[i],SL_CB);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkBeginCommandBuffer(VkCommandBuffer cb,const VkCommandBufferBeginInfo*p){GD*d=sl_cbdev(cb);
VkResult result=((PFN_vkBeginCommandBuffer)raw(d,"vkBeginCommandBuffer"))(cb,p);if(result==VK_SUCCESS)sl_reset((uintptr_t)cb,SL_CB);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkResetCommandBuffer(VkCommandBuffer cb,VkCommandBufferResetFlags flags){GD*d=sl_cbdev(cb);
VkResult result=((PFN_vkResetCommandBuffer)raw(d,"vkResetCommandBuffer"))(cb,flags);if(result==VK_SUCCESS)sl_reset((uintptr_t)cb,SL_CB);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkResetCommandPool(VkDevice v,VkCommandPool pool,VkCommandPoolResetFlags flags){GD*d=dev(v);
VkResult result=((PFN_vkResetCommandPool)raw(d,"vkResetCommandPool"))(v,pool,flags);if(result==VK_SUCCESS)sl_pool(d,(uintptr_t)pool,SL_CB,0);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyCommandPool(VkDevice v,VkCommandPool pool,const VkAllocationCallbacks*a){GD*d=dev(v);
((PFN_vkDestroyCommandPool)raw(d,"vkDestroyCommandPool"))(v,pool,a);sl_pool(d,(uintptr_t)pool,SL_CB,1);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkAllocateDescriptorSets(VkDevice v,const VkDescriptorSetAllocateInfo*p,VkDescriptorSet*h){GD*d=dev(v);
VkResult result=((PFN_vkAllocateDescriptorSets)raw(d,"vkAllocateDescriptorSets"))(v,p,h);if(result==VK_SUCCESS)for(uint32_t i=0;i<p->descriptorSetCount;i++)sl_group_new(d,(uintptr_t)h[i],SL_SET,(uintptr_t)p->descriptorPool);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkFreeDescriptorSets(VkDevice v,VkDescriptorPool pool,uint32_t n,const VkDescriptorSet*h){GD*d=dev(v);
VkResult result=((PFN_vkFreeDescriptorSets)raw(d,"vkFreeDescriptorSets"))(v,pool,n,h);if(result==VK_SUCCESS)for(uint32_t i=0;i<n;i++)sl_remove_group(d,(uintptr_t)h[i],SL_SET);return result;}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkResetDescriptorPool(VkDevice v,VkDescriptorPool pool,VkDescriptorPoolResetFlags flags){GD*d=dev(v);
VkResult result=((PFN_vkResetDescriptorPool)raw(d,"vkResetDescriptorPool"))(v,pool,flags);if(result==VK_SUCCESS)sl_pool(d,(uintptr_t)pool,SL_SET,1);return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyDescriptorPool(VkDevice v,VkDescriptorPool pool,const VkAllocationCallbacks*a){GD*d=dev(v);
((PFN_vkDestroyDescriptorPool)raw(d,"vkDestroyDescriptorPool"))(v,pool,a);sl_pool(d,(uintptr_t)pool,SL_SET,1);}
static VKAPI_ATTR VkResult VKAPI_CALL sl_vkCreateFramebuffer(VkDevice v,const VkFramebufferCreateInfo*p,const VkAllocationCallbacks*a,VkFramebuffer*h){GD*d=dev(v);
VkResult result=((PFN_vkCreateFramebuffer)raw(d,"vkCreateFramebuffer"))(v,p,a,h);if(result==VK_SUCCESS){sl_group_new(d,(uintptr_t)*h,SL_FB,0);if(!(p->flags&VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT))for(uint32_t i=0;i<p->attachmentCount;i++)sl_ref((uintptr_t)*h,SL_FB,(uintptr_t)p->pAttachments[i],SL_VIEW);}return result;}
static VKAPI_ATTR void VKAPI_CALL sl_vkDestroyFramebuffer(VkDevice v,VkFramebuffer h,const VkAllocationCallbacks*a){GD*d=dev(v);
((PFN_vkDestroyFramebuffer)raw(d,"vkDestroyFramebuffer"))(v,h,a);sl_remove_group(d,(uintptr_t)h,SL_FB);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdCopyBuffer(VkCommandBuffer cb,VkBuffer src,VkBuffer dst,uint32_t n,const VkBufferCopy*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_BUFFER);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_BUFFER);
((PFN_vkCmdCopyBuffer)raw(d,"vkCmdCopyBuffer"))(cb,src,dst,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdCopyBufferToImage(VkCommandBuffer cb,VkBuffer src,VkImage dst,VkImageLayout layout,uint32_t n,const VkBufferImageCopy*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_BUFFER);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_IMAGE);
((PFN_vkCmdCopyBufferToImage)raw(d,"vkCmdCopyBufferToImage"))(cb,src,dst,layout,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdCopyImageToBuffer(VkCommandBuffer cb,VkImage src,VkImageLayout layout,VkBuffer dst,uint32_t n,const VkBufferImageCopy*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_IMAGE);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_BUFFER);
((PFN_vkCmdCopyImageToBuffer)raw(d,"vkCmdCopyImageToBuffer"))(cb,src,layout,dst,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdCopyImage(VkCommandBuffer cb,VkImage src,VkImageLayout sl,VkImage dst,VkImageLayout dl,uint32_t n,const VkImageCopy*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_IMAGE);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_IMAGE);
((PFN_vkCmdCopyImage)raw(d,"vkCmdCopyImage"))(cb,src,sl,dst,dl,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBlitImage(VkCommandBuffer cb,VkImage src,VkImageLayout sl,VkImage dst,VkImageLayout dl,uint32_t n,const VkImageBlit*p,VkFilter filter){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_IMAGE);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_IMAGE);
((PFN_vkCmdBlitImage)raw(d,"vkCmdBlitImage"))(cb,src,sl,dst,dl,n,p,filter);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdResolveImage(VkCommandBuffer cb,VkImage src,VkImageLayout sl,VkImage dst,VkImageLayout dl,uint32_t n,const VkImageResolve*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)src,SL_IMAGE);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)dst,SL_IMAGE);
((PFN_vkCmdResolveImage)raw(d,"vkCmdResolveImage"))(cb,src,sl,dst,dl,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdFillBuffer(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,VkDeviceSize size,uint32_t data){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdFillBuffer)raw(d,"vkCmdFillBuffer"))(cb,h,offset,size,data);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdUpdateBuffer(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,VkDeviceSize size,const void*data){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdUpdateBuffer)raw(d,"vkCmdUpdateBuffer"))(cb,h,offset,size,data);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdClearColorImage(VkCommandBuffer cb,VkImage h,VkImageLayout layout,const VkClearColorValue*value,uint32_t n,const VkImageSubresourceRange*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_IMAGE);
((PFN_vkCmdClearColorImage)raw(d,"vkCmdClearColorImage"))(cb,h,layout,value,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdClearDepthStencilImage(VkCommandBuffer cb,VkImage h,VkImageLayout layout,const VkClearDepthStencilValue*value,uint32_t n,const VkImageSubresourceRange*p){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_IMAGE);
((PFN_vkCmdClearDepthStencilImage)raw(d,"vkCmdClearDepthStencilImage"))(cb,h,layout,value,n,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBindVertexBuffers(VkCommandBuffer cb,uint32_t first,uint32_t n,const VkBuffer*h,const VkDeviceSize*offsets){GD*d=sl_cbdev(cb);for(uint32_t i=0;i<n;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h[i],SL_BUFFER);}
((PFN_vkCmdBindVertexBuffers)raw(d,"vkCmdBindVertexBuffers"))(cb,first,n,h,offsets);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBindIndexBuffer(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,VkIndexType type){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdBindIndexBuffer)raw(d,"vkCmdBindIndexBuffer"))(cb,h,offset,type);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBindTransformFeedbackBuffersEXT(VkCommandBuffer cb,uint32_t first,uint32_t n,const VkBuffer*h,const VkDeviceSize*offsets,const VkDeviceSize*sizes){GD*d=sl_cbdev(cb);for(uint32_t i=0;i<n;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h[i],SL_BUFFER);}
((PFN_vkCmdBindTransformFeedbackBuffersEXT)raw(d,"vkCmdBindTransformFeedbackBuffersEXT"))(cb,first,n,h,offsets,sizes);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDispatchIndirect(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdDispatchIndirect)raw(d,"vkCmdDispatchIndirect"))(cb,h,offset);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDrawIndirect(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,uint32_t count,uint32_t stride){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdDrawIndirect)raw(d,"vkCmdDrawIndirect"))(cb,h,offset,count,stride);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDrawIndexedIndirect(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,uint32_t count,uint32_t stride){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdDrawIndexedIndirect)raw(d,"vkCmdDrawIndexedIndirect"))(cb,h,offset,count,stride);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDrawMeshTasksIndirectEXT(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,uint32_t count,uint32_t stride){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);
((PFN_vkCmdDrawMeshTasksIndirectEXT)raw(d,"vkCmdDrawMeshTasksIndirectEXT"))(cb,h,offset,count,stride);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDrawIndirectCount(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,VkBuffer countBuffer,VkDeviceSize countOffset,uint32_t max,uint32_t stride){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)countBuffer,SL_BUFFER);
((PFN_vkCmdDrawIndirectCount)raw(d,"vkCmdDrawIndirectCount"))(cb,h,offset,countBuffer,countOffset,max,stride);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdDrawIndexedIndirectCount(VkCommandBuffer cb,VkBuffer h,VkDeviceSize offset,VkBuffer countBuffer,VkDeviceSize countOffset,uint32_t max,uint32_t stride){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h,SL_BUFFER);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)countBuffer,SL_BUFFER);
((PFN_vkCmdDrawIndexedIndirectCount)raw(d,"vkCmdDrawIndexedIndirectCount"))(cb,h,offset,countBuffer,countOffset,max,stride);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBindDescriptorSets(VkCommandBuffer cb,VkPipelineBindPoint point,VkPipelineLayout layout,uint32_t first,uint32_t n,const VkDescriptorSet*h,uint32_t dynamicCount,const uint32_t*offsets){GD*d=sl_cbdev(cb);for(uint32_t i=0;i<n;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h[i],SL_SET);}
((PFN_vkCmdBindDescriptorSets)raw(d,"vkCmdBindDescriptorSets"))(cb,point,layout,first,n,h,dynamicCount,offsets);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdExecuteCommands(VkCommandBuffer cb,uint32_t n,const VkCommandBuffer*h){GD*d=sl_cbdev(cb);for(uint32_t i=0;i<n;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)h[i],SL_CB);}
((PFN_vkCmdExecuteCommands)raw(d,"vkCmdExecuteCommands"))(cb,n,h);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBeginRenderPass(VkCommandBuffer cb,const VkRenderPassBeginInfo*p,VkSubpassContents contents){GD*d=sl_cbdev(cb);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->framebuffer,SL_FB);for(const VkBaseInStructure*b=p->pNext;b;b=b->pNext)if(b->sType==VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO){const VkRenderPassAttachmentBeginInfo*a=(const void*)b;for(uint32_t i=0;i<a->attachmentCount;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)a->pAttachments[i],SL_VIEW);}}
((PFN_vkCmdBeginRenderPass)raw(d,"vkCmdBeginRenderPass"))(cb,p,contents);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdBeginRendering(VkCommandBuffer cb,const VkRenderingInfo*p){GD*d=sl_cbdev(cb);for(uint32_t i=0;i<p->colorAttachmentCount;i++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pColorAttachments[i].imageView,SL_VIEW);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pColorAttachments[i].resolveImageView,SL_VIEW);}if(p->pDepthAttachment){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pDepthAttachment->imageView,SL_VIEW);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pDepthAttachment->resolveImageView,SL_VIEW);}if(p->pStencilAttachment){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pStencilAttachment->imageView,SL_VIEW);sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)p->pStencilAttachment->resolveImageView,SL_VIEW);}
((PFN_vkCmdBeginRendering)raw(d,"vkCmdBeginRendering"))(cb,p);}
static VKAPI_ATTR void VKAPI_CALL sl_vkCmdPipelineBarrier(VkCommandBuffer cb,VkPipelineStageFlags src,VkPipelineStageFlags dst,VkDependencyFlags dep,uint32_t mc,const VkMemoryBarrier*m,uint32_t bc,const VkBufferMemoryBarrier*b,uint32_t ic,const VkImageMemoryBarrier*i){GD*d=sl_cbdev(cb);for(uint32_t j=0;j<bc;j++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)b[j].buffer,SL_BUFFER);}for(uint32_t j=0;j<ic;j++){sl_ref((uintptr_t)cb,SL_CB,(uintptr_t)i[j].image,SL_IMAGE);}
((PFN_vkCmdPipelineBarrier)raw(d,"vkCmdPipelineBarrier"))(cb,src,dst,dep,mc,m,bc,b,ic,i);}
static VKAPI_ATTR void VKAPI_CALL sl_vkUpdateDescriptorSets(VkDevice v,uint32_t n,const VkWriteDescriptorSet*w,uint32_t cn,const VkCopyDescriptorSet*c){GD*d=dev(v);
((PFN_vkUpdateDescriptorSets)raw(d,"vkUpdateDescriptorSets"))(v,n,w,cn,c);
 for(uint32_t i=0;i<n;i++){uint64_t h=(uintptr_t)w[i].dstSet;
 // Conservative union across writes. Never claim each member was consumed by a shader.
 for(uint32_t j=0;j<w[i].descriptorCount;j++)switch(w[i].descriptorType){
 case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:sl_ref(h,SL_SET,(uintptr_t)w[i].pImageInfo[j].imageView,SL_VIEW);break;
 case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:sl_ref(h,SL_SET,(uintptr_t)w[i].pBufferInfo[j].buffer,SL_BUFFER);break;
 case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:sl_ref(h,SL_SET,(uintptr_t)w[i].pTexelBufferView[j],SL_BUFFERVIEW);break;
 case VK_DESCRIPTOR_TYPE_SAMPLER:break;default:InterlockedIncrement64(&sl_gaps);break;}}
 if(cn)InterlockedIncrement64(&sl_gaps);
}

static VKAPI_ATTR void VKAPI_CALL sl_sparse_req(VkDevice v,VkImage image,uint32_t*n,VkSparseImageMemoryRequirements*p){
 GD*d=dev(v);uint32_t capacity=p?*n:0;((PFN_vkGetImageSparseMemoryRequirements)raw(d,"vkGetImageSparseMemoryRequirements"))(v,image,n,p);
 if(p&&sl_enter()){for(uint32_t i=0;i<*n&&i<capacity;i++){SLE e=sl_event(214,0,(uintptr_t)v,(uintptr_t)image,SL_IMAGE);e.w[8]=p[i].formatProperties.aspectMask;e.w[9]=p[i].formatProperties.imageGranularity.width;e.w[10]=p[i].formatProperties.imageGranularity.height;e.w[11]=p[i].formatProperties.imageGranularity.depth;e.w[12]=p[i].formatProperties.flags;e.w[13]=p[i].imageMipTailFirstLod;e.w[14]=p[i].imageMipTailSize;e.w[15]=p[i].imageMipTailOffset;e.w[16]=p[i].imageMipTailStride;sl_put(e,1);}sl_leave();}
}
static VKAPI_ATTR VkResult VKAPI_CALL sl_end_cb(VkCommandBuffer cb){GD*d=sl_cbdev(cb);VkResult r=((PFN_vkEndCommandBuffer)raw(d,"vkEndCommandBuffer"))(cb);if(sl_enter()){SLGroup*g=sl_group((uintptr_t)cb,SL_CB,0);SLE e=sl_event(225,0,d?(uintptr_t)d->device:0,(uintptr_t)cb,SL_CB);e.w[8]=g?g->revision:0;e.w[9]=(uint64_t)(int64_t)r;sl_put(e,0);sl_leave();}return r;}
// Explicit coverage gaps on template/descriptor-address paths. Do not inspect
// opaque driver data or pretend these references were captured.
static VKAPI_ATTR void VKAPI_CALL sl_template(VkDevice v,VkDescriptorSet set,VkDescriptorUpdateTemplate t,const void*p){GD*d=dev(v);InterlockedIncrement64(&sl_gaps);((PFN_vkUpdateDescriptorSetWithTemplate)raw(d,"vkUpdateDescriptorSetWithTemplate"))(v,set,t,p);}
static VKAPI_ATTR void VKAPI_CALL sl_push_template(VkCommandBuffer cb,VkDescriptorUpdateTemplate t,VkPipelineLayout l,uint32_t set,const void*p){GD*d=sl_cbdev(cb);InterlockedIncrement64(&sl_gaps);((PFN_vkCmdPushDescriptorSetWithTemplateKHR)raw(d,"vkCmdPushDescriptorSetWithTemplateKHR"))(cb,t,l,set,p);}

static PFN_vkVoidFunction sl_wrap(const char*n){
 if(!strcmp(n,"vkGetImageSparseMemoryRequirements"))return (PFN_vkVoidFunction)sl_sparse_req;
 if(!strcmp(n,"vkEndCommandBuffer"))return (PFN_vkVoidFunction)sl_end_cb;
 if(!strcmp(n,"vkUpdateDescriptorSetWithTemplate"))return (PFN_vkVoidFunction)sl_template;
 if(!strcmp(n,"vkCmdPushDescriptorSetWithTemplateKHR"))return (PFN_vkVoidFunction)sl_push_template;
 if(!strcmp(n,"vkCreateBuffer"))return (PFN_vkVoidFunction)sl_vkCreateBuffer;
 if(!strcmp(n,"vkDestroyBuffer"))return (PFN_vkVoidFunction)sl_vkDestroyBuffer;
 if(!strcmp(n,"vkCreateImage"))return (PFN_vkVoidFunction)sl_vkCreateImage;
 if(!strcmp(n,"vkDestroyImage"))return (PFN_vkVoidFunction)sl_vkDestroyImage;
 if(!strcmp(n,"vkCreateImageView"))return (PFN_vkVoidFunction)sl_vkCreateImageView;
 if(!strcmp(n,"vkDestroyImageView"))return (PFN_vkVoidFunction)sl_vkDestroyImageView;
 if(!strcmp(n,"vkCreateBufferView"))return (PFN_vkVoidFunction)sl_vkCreateBufferView;
 if(!strcmp(n,"vkDestroyBufferView"))return (PFN_vkVoidFunction)sl_vkDestroyBufferView;
 if(!strcmp(n,"vkBindBufferMemory"))return (PFN_vkVoidFunction)sl_vkBindBufferMemory;
 if(!strcmp(n,"vkGetBufferMemoryRequirements"))return (PFN_vkVoidFunction)sl_vkGetBufferMemoryRequirements;
 if(!strcmp(n,"vkBindBufferMemory2"))return (PFN_vkVoidFunction)sl_vkBindBufferMemory2;
 if(!strcmp(n,"vkBindImageMemory"))return (PFN_vkVoidFunction)sl_vkBindImageMemory;
 if(!strcmp(n,"vkGetImageMemoryRequirements"))return (PFN_vkVoidFunction)sl_vkGetImageMemoryRequirements;
 if(!strcmp(n,"vkBindImageMemory2"))return (PFN_vkVoidFunction)sl_vkBindImageMemory2;
 if(!strcmp(n,"vkAllocateCommandBuffers"))return (PFN_vkVoidFunction)sl_vkAllocateCommandBuffers;
 if(!strcmp(n,"vkFreeCommandBuffers"))return (PFN_vkVoidFunction)sl_vkFreeCommandBuffers;
 if(!strcmp(n,"vkBeginCommandBuffer"))return (PFN_vkVoidFunction)sl_vkBeginCommandBuffer;
 if(!strcmp(n,"vkResetCommandBuffer"))return (PFN_vkVoidFunction)sl_vkResetCommandBuffer;
 if(!strcmp(n,"vkResetCommandPool"))return (PFN_vkVoidFunction)sl_vkResetCommandPool;
 if(!strcmp(n,"vkDestroyCommandPool"))return (PFN_vkVoidFunction)sl_vkDestroyCommandPool;
 if(!strcmp(n,"vkAllocateDescriptorSets"))return (PFN_vkVoidFunction)sl_vkAllocateDescriptorSets;
 if(!strcmp(n,"vkFreeDescriptorSets"))return (PFN_vkVoidFunction)sl_vkFreeDescriptorSets;
 if(!strcmp(n,"vkResetDescriptorPool"))return (PFN_vkVoidFunction)sl_vkResetDescriptorPool;
 if(!strcmp(n,"vkDestroyDescriptorPool"))return (PFN_vkVoidFunction)sl_vkDestroyDescriptorPool;
 if(!strcmp(n,"vkCreateFramebuffer"))return (PFN_vkVoidFunction)sl_vkCreateFramebuffer;
 if(!strcmp(n,"vkDestroyFramebuffer"))return (PFN_vkVoidFunction)sl_vkDestroyFramebuffer;
 if(!strcmp(n,"vkCmdCopyBuffer"))return (PFN_vkVoidFunction)sl_vkCmdCopyBuffer;
 if(!strcmp(n,"vkCmdCopyBufferToImage"))return (PFN_vkVoidFunction)sl_vkCmdCopyBufferToImage;
 if(!strcmp(n,"vkCmdCopyImageToBuffer"))return (PFN_vkVoidFunction)sl_vkCmdCopyImageToBuffer;
 if(!strcmp(n,"vkCmdCopyImage"))return (PFN_vkVoidFunction)sl_vkCmdCopyImage;
 if(!strcmp(n,"vkCmdBlitImage"))return (PFN_vkVoidFunction)sl_vkCmdBlitImage;
 if(!strcmp(n,"vkCmdResolveImage"))return (PFN_vkVoidFunction)sl_vkCmdResolveImage;
 if(!strcmp(n,"vkCmdFillBuffer"))return (PFN_vkVoidFunction)sl_vkCmdFillBuffer;
 if(!strcmp(n,"vkCmdUpdateBuffer"))return (PFN_vkVoidFunction)sl_vkCmdUpdateBuffer;
 if(!strcmp(n,"vkCmdClearColorImage"))return (PFN_vkVoidFunction)sl_vkCmdClearColorImage;
 if(!strcmp(n,"vkCmdClearDepthStencilImage"))return (PFN_vkVoidFunction)sl_vkCmdClearDepthStencilImage;
 if(!strcmp(n,"vkCmdBindVertexBuffers"))return (PFN_vkVoidFunction)sl_vkCmdBindVertexBuffers;
 if(!strcmp(n,"vkCmdBindIndexBuffer"))return (PFN_vkVoidFunction)sl_vkCmdBindIndexBuffer;
 if(!strcmp(n,"vkCmdBindTransformFeedbackBuffersEXT"))return (PFN_vkVoidFunction)sl_vkCmdBindTransformFeedbackBuffersEXT;
 if(!strcmp(n,"vkCmdDispatchIndirect"))return (PFN_vkVoidFunction)sl_vkCmdDispatchIndirect;
 if(!strcmp(n,"vkCmdDrawIndirect"))return (PFN_vkVoidFunction)sl_vkCmdDrawIndirect;
 if(!strcmp(n,"vkCmdDrawIndexedIndirect"))return (PFN_vkVoidFunction)sl_vkCmdDrawIndexedIndirect;
 if(!strcmp(n,"vkCmdDrawMeshTasksIndirectEXT"))return (PFN_vkVoidFunction)sl_vkCmdDrawMeshTasksIndirectEXT;
 if(!strcmp(n,"vkCmdDrawIndirectCount"))return (PFN_vkVoidFunction)sl_vkCmdDrawIndirectCount;
 if(!strcmp(n,"vkCmdDrawIndexedIndirectCount"))return (PFN_vkVoidFunction)sl_vkCmdDrawIndexedIndirectCount;
 if(!strcmp(n,"vkCmdBindDescriptorSets"))return (PFN_vkVoidFunction)sl_vkCmdBindDescriptorSets;
 if(!strcmp(n,"vkCmdExecuteCommands"))return (PFN_vkVoidFunction)sl_vkCmdExecuteCommands;
 if(!strcmp(n,"vkCmdBeginRenderPass"))return (PFN_vkVoidFunction)sl_vkCmdBeginRenderPass;
 if(!strcmp(n,"vkCmdBeginRendering"))return (PFN_vkVoidFunction)sl_vkCmdBeginRendering;
 if(!strcmp(n,"vkCmdPipelineBarrier"))return (PFN_vkVoidFunction)sl_vkCmdPipelineBarrier;
 if(!strcmp(n,"vkUpdateDescriptorSets"))return (PFN_vkVoidFunction)sl_vkUpdateDescriptorSets;
 return NULL;}
