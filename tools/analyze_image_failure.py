"""Image transaction decoder: local failure is separate from actual VkResult."""
import argparse,json,struct,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('sparse',Path(__file__).with_name('analyze_sparse_lifetime.py'));sparse=importlib.util.module_from_spec(spec);spec.loader.exec_module(sparse)
names={240:'IMAGE_BEGIN',241:'IMAGE_ATTEMPT_BEGIN',242:'IMAGE_ATTEMPT_END',243:'IMAGE_RECLAIM',244:'IMAGE_END',245:'ABORT_FALLBACK',248:'NESTED_OWNER_UNTRACKED'}
sparse.history.NAMES.update(names)
def decode(path):
 out=sparse.decode(path);b=Path(path).read_bytes();rows=[struct.unpack_from('<128Q',b,i) for i in range(0,len(b)-len(b)%1024,1024)]
 tx={};seen=set()
 for w in rows:
  k=w[25] if w[1]==100 else w[1]
  if k not in names and w[1] not in (10,103,104):continue
  ident=(w[1],w[2],w[3],w[4],w[31]);
  if ident in seen:continue
  seen.add(ident)
  tid=w[28] if w[1]==10 else w[2]
  if w[1] in (103,104):tid=w[31]
  if not tid:continue
  t=tx.setdefault(str(tid),{'id':tid,'events':[],'os_samples':[],'gpu_samples':[]})
  if w[1]==103:
   t['os_samples'].append(dict(attempt=w[24],begin_qpc=w[3],end_qpc=w[4],physical_valid=bool(w[32]),physical_total=w[33],physical_available=w[34],commit_valid=bool(w[35]),page_size=w[36],commit_pages=w[37],commit_limit_pages=w[38],process_valid=bool(w[39]),private_bytes=w[40],working_set_bytes=w[41]));continue
  if w[1]==104:
   t['gpu_samples'].append(dict(attempt=w[24],begin_qpc=w[3],end_qpc=w[4],valid=bool(w[10]),heaps=[dict(heap=w[32+i*3],usage=w[33+i*3],budget=w[34+i*3]) for i in range(min(w[11],16))]));continue
  v=sparse.history.signed(w[5]);e=dict(operation=names.get(k,'vkAllocateMemory'),event_id=w[2],attempt=w[24],activity_phase=w[26],begin_qpc=w[3],end_qpc=w[4],actual_vk_result=None if v==2147483647 else v,owner=hex(w[27]),requested_bytes=w[22],memory_type=w[23],handle=hex(w[9]),flags=w[10],free_completed_bytes=w[15],free_completed_calls=w[16],unknown_size_frees=w[17])
  if k==243:e.update(reclaim_phase='BEGIN' if w[10]==0 else 'END',requested_reclaim=w[32],reported_reclaim=w[33])
  if k==244:e.update(local_success=bool(w[10]),baseline_free_bytes=w[32],baseline_free_calls=w[33],baseline_unknown_frees=w[34],failed_allocation_seen=bool(w[35]))
  t['events'].append(e)
 out['image_transactions']=list(tx.values());out['image_limits']=['Free counters are global across traced devices/threads, not exclusive ownership of this transaction.','Reported reclamation is not vkFreeMemory completion. Unknown-sized frees must not be silently treated as zero.','VkResult null means no observed vkAllocateMemory in that attempt, not VK_SUCCESS.','OS/GPU samples are sequential observations after a failed allocation or at final failure.','Only retained/explicitly persisted events are available; nested image owners are flagged rather than assigned a false identity.']
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output');a=p.parse_args();s=json.dumps(decode(a.input),indent=2)
 if a.output:Path(a.output).write_text(s+'\n',encoding='utf-8')
 else:print(s)
