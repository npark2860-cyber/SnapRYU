"""Decode bounded GPU history. No inferred GPU causation or lifetime guarantees."""
import argparse,json,struct
from pathlib import Path
NAMES={1:'vkQueueSubmit',2:'vkQueueSubmit2',3:'vkQueuePresentKHR',4:'vkWaitSemaphores',5:'vkGetSemaphoreCounterValue',6:'vkWaitForFences',7:'vkGetFenceStatus',8:'vkQueueWaitIdle',9:'vkDeviceWaitIdle',10:'vkAllocateMemory',11:'vkFreeMemory',12:'vkQueueBindSparse',99:'READY',100:'FIRST_ERROR',101:'HISTORY_META',102:'LAST_ACCEPTED',103:'OS_MEMORY',104:'GPU_BUDGET',105:'DEVICE_FAULT_COUNTS',199:'DUMP_END'}
ITEMS={1:'command_buffer',2:'wait_semaphore',3:'signal_semaphore',4:'present_image',5:'fence'}
def signed(v):return v if v<2**63 else v-2**64
def event(w):
 kind=w[25] if w[1] in (100,102) else w[1]
 result=signed(w[5]) if w[19] else None
 state='IN_FLIGHT_OR_END_NOT_RETAINED'
 if w[19]:
  state='ERROR' if result<0 else 'NON_ERROR_RESULT'
  if result==0:
   if kind in (1,2,12):state='ACCEPTED_NOT_COMPLETED'
   elif kind==4:state='AT_LEAST_ONE_WAIT_SATISFIED' if w[10]&1 else 'ALL_WAIT_VALUES_REACHED'
   elif kind==5:state='COUNTER_OBSERVED'
   elif kind==6:state='ALL_FENCES_SIGNALED' if w[10] else 'AT_LEAST_ONE_FENCE_SIGNALED'
   elif kind==7:state='FENCE_SIGNALED'
   elif kind in (8,9):state='IDLE_RETURNED'
   elif kind==11:state='FREE_RETURNED'
  if result==2:state='TIMEOUT_NOT_COMPLETION'
 return dict(id=w[2],operation=NAMES.get(kind,str(kind)),device=hex(w[6]),device_generation=w[21],queue=hex(w[7]),thread=w[8],begin_qpc=w[3],end_qpc=w[4],result=result,phase=w[19],state=state,fence_or_memory=hex(w[9]),flags=w[10],last_accepted_id=w[14],free_completed_bytes=w[15],free_completed_calls=w[16],unknown_size_frees=w[17],caller=hex(w[18]),root_id=w[31],total_items=w[11],stored_items=w[12],items_truncated=w[11]>w[12],extra_size_or_timeout=w[22],extra_type_or_allocation_id=w[23],items=[dict(kind=ITEMS.get(w[32+i*4],str(w[32+i*4])),submit_group=w[33+i*4],handle=hex(w[34+i*4]),value=None if w[35+i*4]==2**64-1 else w[35+i*4]) for i in range(min(w[12],24))])
def decode(path):
 b=Path(path).read_bytes();rows=[struct.unpack_from('<128Q',b,i) for i in range(0,len(b)-len(b)%1024,1024)]
 if any(w[0]!=1 or w[1] not in NAMES for w in rows):raise ValueError('Unsupported or corrupt history record')
 out=dict(file=str(path),record_count=len(rows),trailing_bytes=len(b)%1024,ready=any(w[1]==99 for w in rows),failures=[])
 ready=next((w for w in rows if w[1]==99),None)
 if ready:out['startup']={'qpc':ready[3],'qpc_frequency':ready[32],'exe_base':hex(ready[33]),'pid':ready[34],'utc_filetime':ready[35]}
 for root in (w for w in rows if w[1]==100):
  related=[w for w in rows if w[31]==root[2]];f={'root_id':root[2],'error':event(root),'dump_complete':any(w[1]==199 for w in related),'history':[],'last_accepted':[],'limits':['Acceptance is not completion. Wait-ANY does not prove every wait completed.','Handles may be reused; no semaphore/command-buffer lifetime generation is tracked.','History is bounded and may drop records. First observed error is not the physical fault time.']}
  for w in related:
   if w[1]<=12:f['history'].append(event(w))
   elif w[1]==102:f['last_accepted'].append(event(w))
   elif w[1]==101:f['history_meta']=dict(captured=bool(w[10]),retained=w[11],dropped=w[13],free_completed_bytes=w[15],free_completed_calls=w[16],unknown_size_frees=w[17],begin_qpc=w[3],end_qpc=w[4],scope='all traced devices, cumulative since process start')
   elif w[1]==103:f['os_memory']=dict(begin_qpc=w[3],end_qpc=w[4],physical_valid=bool(w[32]),physical_total=w[33],physical_available=w[34],commit_valid=bool(w[35]),page_size=w[36],commit_pages=w[37],commit_limit_pages=w[38],process_valid=bool(w[39]),private_bytes=w[40],working_set_bytes=w[41])
   elif w[1]==104:f['gpu_budget']=dict(begin_qpc=w[3],end_qpc=w[4],valid=bool(w[10]),heaps=[dict(heap=w[32+i*3],usage=w[33+i*3],budget=w[34+i*3]) for i in range(min(w[11],16))])
   elif w[1]==105:f['device_fault']=dict(feature_enabled=bool(w[10]),result=signed(w[5]) if w[26] else None,address_count=w[32],vendor_count=w[33],vendor_binary_size=w[34],details_collected=False)
  out['failures'].append(f)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output');a=p.parse_args();text=json.dumps(decode(a.input),indent=2)
 if a.output:Path(a.output).write_text(text+'\n',encoding='utf-8')
 else:print(text)
