"""Decode sparse/lifetime extension without treating conservative refs as GPU accesses."""
import argparse,json,struct,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('history',Path(__file__).with_name('analyze_gpu_history.py'))
history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)
KINDS={208:'LIFETIME_READY',209:'LIFETIME_META',210:'CREATE',211:'DESTROY_OR_FREE_RETURNED',212:'BIND_MEMORY',213:'MEMORY_REQUIREMENTS',214:'SPARSE_REQUIREMENTS',215:'IMAGE_CREATE',220:'SUBMITTED_CB',221:'RESOURCE_AT_SUBMIT',222:'UNKNOWN_RESOURCE',223:'GROUP_AT_SUBMIT',224:'SUBMITTED_CB_END',225:'END_COMMAND_BUFFER',230:'SPARSE_BUFFER',231:'SPARSE_OPAQUE_IMAGE',232:'SPARSE_IMAGE_TILE',233:'SPARSE_BATCH'}
history.NAMES.update(KINDS)
def decode(path):
 out=history.decode(path);b=Path(path).read_bytes();rows=[struct.unpack_from('<128Q',b,i) for i in range(0,len(b)-len(b)%1024,1024)]
 ready=next((w for w in rows if w[1]==208),None)
 if ready:out['lifetime_startup']={'fixed_storage_bytes':ready[32],'object_capacity':ready[33],'group_capacity':ready[34],'refs_per_group':ready[35],'journal_capacity':ready[36],'sparse_capacity':ready[37]}
 for f in out['failures']:
  f['lifetime']=[]
  f['limits']+=['Sparse and lifetime journals are bounded; missing data is UNKNOWN, never evidence of safety.','Descriptor refs are conservative unions; a stale union member is not proof of shader use.','Template and descriptor-address paths, KHR-only aliases, secondary inheritance and opaque shader addresses may be untracked.','Resource state is sampled before submission; destruction after submission is in the retained lifecycle journal only.','No complete resident sparse mapping is reconstructed. A successful bind is acceptance, not completion.']
  for w in rows:
   if w[31]!=f['root_id']:continue
   if w[1]==209:
    f['lifetime_meta']=dict(captured=bool(w[32]),gaps_before=w[33],journal_total=w[34],journal_retained=w[35],sparse_total=w[36],sparse_retained=w[37],gaps_after=w[38]);continue
   if w[1] not in KINDS or w[1]<210:continue
   a=w[32:64];e=dict(operation=KINDS[w[1]],transaction_id=a[1],qpc=a[2],device=hex(a[3]),handle=hex(a[4]),object_kind=a[5],generation=a[6],gaps=a[7],payload=list(a[8:]),root_id=w[31])
   if w[1] in (230,231,232):
    e.update(submit_group=a[8],resource_index=a[9],bind_index=a[10],memory=hex(a[14]),memory_generation=a[15],memory_offset=a[16],allocation_bytes=a[17],memory_alive=bool(a[18]),memory_epoch=a[19],linear_bounds=['UNBIND','UNKNOWN','WITHIN_ALLOCATION','OUTSIDE_ALLOCATION'][a[20]] if a[20]<4 else 'INVALID')
    if w[1]==232:e.update(aspect=a[11],mip=a[12],flags=a[13],layer=a[21],offset=[history.signed(x) for x in a[22:25]],extent=list(a[25:28]))
    else:e.update(resource_offset=a[11],size=a[12],flags=a[13])
   elif w[1]==221:e.update(expected_generation=a[8],alive=bool(a[9]),parent=hex(a[10]),parent_generation=a[11],memory=hex(a[12]),memory_generation=a[13],memory_offset=a[14],size=a[15],aux=a[16],created_qpc=a[17],destroyed_qpc=a[18],metadata_epoch=a[19])
   elif w[1] in (220,224):e.update(recording_revision=a[8],reference_count=a[9],reference_overflow=a[10],submit_group=a[11],known=bool(a[12]),resolution_truncated=bool(a[14]))
   elif w[1]==233:e.update(total_binds=a[8],retained_binds=a[9],submit_count=a[10],fence=hex(a[11]))
   f['lifetime'].append(e)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output');a=p.parse_args();s=json.dumps(decode(a.input),indent=2)
 if a.output:Path(a.output).write_text(s+'\n',encoding='utf-8')
 else:print(s)
