"""Run the R21 retirement helpers against a deterministic fence and Vulkan allocator."""
from pathlib import Path
import os, subprocess
root = Path(__file__).resolve().parents[3]
out = root/'build/oot-verify/r21'
out.mkdir(exist_ok=True, parents=True)
tools = Path("C:/msys64/clangarm64/bin")
os.environ['PATH']=str(tools)+os.pathsep+os.environ['PATH']
core=(root/'modules/nvn_sw2/dm/windows/gfx_vk_core.c').read_text('utf8')
body=core[core.index('// R21: all map construction'):core.index('const uint8_t *vk_oot_gmem_base(')]
prefix=r"""
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
typedef uint64_t VkBuffer, VkDeviceMemory, VkDeviceSize;
typedef struct {int on,hi,lo;} nvn2_pressure_limits;
static nvn2_pressure_limits limits={1,85,80};
static const nvn2_pressure_limits *nvn2_limits(void) {return &limits;}
static struct {int dev;} V={1};
static int active, recording, enabled=1, fail, g_nvn2_heap_pct=90;
static uint64_t done, last;
static int vk_sub_open(void){return recording;}
static int vk_oot_sharp_playing(void){return active;}
static int dm_env_bool(const char *s,int d){return enabled;}
static uint64_t vk_fence_done(void){return done;}
static uint64_t mtl_last_fence(void){return last;}
enum {OOT_GMEM_BASE=131072,OOT_GMEM_LEAF=131072,OOT_GMEM_MAX_LEAVES=80,
      VK_SUCCESS=0,VK_WHOLE_SIZE=~0U};
static int freed[128],maps[128];
static int vkMapMemory(int dev,VkDeviceMemory mem,int a,unsigned b,int c,void **ptr){
 assert(mem && !freed[mem]);
 maps[mem]++;
 *ptr=maps+mem;return fail;
}
static void vkDestroyBuffer(int dev,VkBuffer b,void *p){
 assert(b>=101 && b<=227 && !freed[b-100]);
}
static void vkFreeMemory(int dev,VkDeviceMemory m,void *p){assert(!freed[m]++);}
"""
main=r"""
int main(void) {
 VkBuffer b=0;VkDeviceMemory m=0;void *p=NULL;
 for(int i=0;i<8;i++){
  active=i&1;recording=i&2;enabled=i&4;assert(!!oot_map_enabled()==(i==7));
 }
 for(int i=0;i<=101;i++){g_nvn2_heap_pct=i;assert(!!oot_map_allowed()==(i>0 && i<93));}
 g_nvn2_heap_pct=90;
 limits.hi=84;assert(!oot_map_allowed());limits.hi=85;
 limits.lo=78;assert(!oot_map_allowed());limits.lo=80;
 limits.on=0;assert(!oot_map_allowed());limits.on=1;
 uint64_t s=OOT_GMEM_BASE*10;
 last=UINT64_MAX;assert(!oot_map_keep(101,1,s));last=24;
 assert(!oot_map_keep(101,1,OOT_GMEM_BASE));assert(!oot_map_keep(101,1,s*10));
 assert(!oot_map_keep(0,1,s));assert(!oot_map_keep(101,0,s));
 assert(oot_map_keep(101,1,s));assert(oot_map_keep(102,2,s));last++;
 assert(oot_map_keep(103,3,s));assert(!oot_map_keep(104,4,s));
 done=24;assert(!oot_map_take(s,&b,&m,&p));assert(!maps[1]&&!maps[2]&&!maps[3]);
 done=25;assert(oot_map_take(s,&b,&m,&p));assert(b==101 && m==1 && p==maps+1);
 assert(!oot_map_take(s/2,&b,&m,&p));assert(freed[2] && !freed[3]);
 done=26;fail=1;assert(!oot_map_take(s,&b,&m,&p));assert(freed[3] && maps[3]==1);
 fail=0;last=27;assert(oot_map_keep(104,4,s));g_nvn2_heap_pct=94;
 assert(!oot_map_take(s,&b,&m,&p));assert(!freed[4]);done=28;
 assert(!oot_map_take(s,&b,&m,&p));assert(freed[4]);g_nvn2_heap_pct=80;
 assert(oot_map_keep(105,5,s));oot_map_idle();oot_map_idle();
 assert(freed[5] && !freed[1] && oot_map_hits==1);
 puts("PASS R21 retirement, size, pressure, disabled/other game, map failure and idle release");
}
"""
for name,cmd,src in [('retire','clang',prefix+body+main),('stages','clang++',r"""
#include "common/oot_compute.h"
#include <cassert>
#include <cstdio>
using namespace Common::OotLongshot;
int main(){
 using H=std::array<std::uint64_t,6>;
 for (auto h:{H{0,0,0,0x588e15549369795fULL,0,0xf16638b51d8e93acULL},
             H{0,0xbf5b5d00c996b5c4ULL,0,0,0,0xf81661db12cb2fbdULL},
             H{0,0xbf5b5d00c996b5c4ULL,0,0,0,0xf7ba8f81e454e70cULL},
             H{0,0xbf5b5d00c996b5c4ULL,0,0,0,0x458c86c81c4062d1ULL}}){
  int stage=h[1]?1:3;
  for(int i=0;i<6;i++){
   assert(ExtraRecordStage(h,i)==(i==stage));
   for(int b=0;b<64;b++){H x=h;x[i]^=1ULL<<b;assert(!ExtraRecordStage(x,stage));}
  }
 }
 puts("PASS R21 four full shader keys, stage selection and 1536 mismatches");
}""")]:
 f=out/('test_'+name+('.c' if cmd=='clang' else '.cpp'))
 f.write_text(src,encoding='utf8')
 subprocess.run([tools/(cmd+'.exe'),'-UNDEBUG','-O2','-Isource/src','-Isnapryu/src',f,'-o',f.with_suffix('.exe')],cwd=root,check=True)
 subprocess.run([f.with_suffix('.exe')],check=True)

# Run the actual production loop with compiled NVN2 geometry under Windows ARM64.
tex = (root/'modules/nvn_sw2/dm/windows/gfx_vk_tex.c').read_text('utf8')
start = tex.index('static int oot_large_astc(')
end = tex.index('\n}\n#endif', start) + 3
gate = tex[tex.index('else if (pitch >= 4096 &&'):][:360]
assert 'vk_oot_sharp_playing() &&' in gate and 'oot_large_astc(' in gate
test = r"""#include <windows.h>
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include "nvn_deswizzle.h"
#include <string.h>

""" + tex[start:end] + r"""
static double timing(void){ LARGE_INTEGER t,f;QueryPerformanceCounter(&t);QueryPerformanceFrequency(&f);return 1000.0*t.QuadPart/f.QuadPart; }
int main(){
 nvn_gob_switch2=1; nvn_texdesc d={.target=1,.format=0x7b,.depth=1};
 unsigned char *src=malloc(64<<20),*a=malloc(32<<20),*b=malloc(32<<20);
 assert(src && a && b);
 for(int i=0;i<(64<<20);++i)src[i]=(uint8_t)(((uint32_t)i*0x173ffb91u)>>24);
 for(unsigned w=3072;w<=6144;w*=2){
  d.width=d.height=w;d.levels=w==3072?12:13;
  for(unsigned code=0;code<=6;code++){
   d.pkg_block_h=code;nvn_texlayout L;nvn_tex_layout(&d,&L);
   assert(L.size<=(64<<20));
   for(int lv=0;lv<3;lv++){uint32_t pitch,rows,slices,bpb;uint64_t base;unsigned th,td;
   assert(!nvn_deswizzle_geom(&d,lv,0,&pitch,&rows,&slices,&base,&th,&td,&bpb));
   size_t n=pitch*rows;
   assert(n+32<(32<<20));memset(a,0x11,n+32);memset(b,0x77,n+32);
   assert(!nvn_deswizzle(&d,lv,0,src,a,pitch));
   assert(oot_large_astc(&d,lv,0,src,b,pitch)==(pitch>=4096));
   if(pitch<4096)continue;
   assert(!memcmp(a,b,n));for(int i=0;i<32;i++)assert(b[n+i]==0x77);
   if(code==0 && lv==0){
    double t1=0,t2=0;
    for(int t=0;t<10;t++){
     double st=timing();
     if(t%2==0){nvn_deswizzle(&d,lv,0,src,a,pitch);t1+=timing()-st;st=timing();}
     oot_large_astc(&d,lv,0,src,b,pitch);t2+=timing()-st;
     if(t%2){st=timing();nvn_deswizzle(&d,lv,0,src,a,pitch);t1+=timing()-st;}
    }
    printf("size=%u pitch=%u rows=%u th=%u elapsed_ms %.4f vs %.4f\n",w,pitch,rows,th,t1/10,t2/10);
    assert(!memcmp(a,b,n));
   }
   }
  }
 }
 nvn_gob_switch2=0;
 assert(!oot_large_astc(&d,0,0,src,b,19664));
 nvn_gob_switch2=1;
 assert(!oot_large_astc(&d,0,1,src,b,19664));
 assert(!oot_large_astc(&d,0,0,src,b,19663));
 assert(!oot_large_astc(&d,3,0,src,b,19664));
 d.format=0x7c;
 assert(!oot_large_astc(&d,0,0,src,b,19664));
 puts("PASS R21 ASTC 5x5 byte comparison and fallback selectors");
 return 0;
}
"""
t = root/'modules/nvn_sw2/dm/gfx/tex'
f = out/'test_large_astc.c'
f.write_text(test,encoding='utf8')
subprocess.run([tools/'clang.exe','-std=c11','-O2','-UNDEBUG','-I'+str(t),f,
                t/'nvn_deswizzle.c',t.parent/'nvn/nvn_tex.c','-o',f.with_suffix('.exe')],cwd=root,check=True)
subprocess.run([f.with_suffix('.exe')],check=True)
