"""Convert local ModelScope header snapshots to layer/module summaries."""
from pathlib import Path
import re,json,math,sys
from collections import Counter
def category(name):
 if name.startswith(('model.visual.', 'vision','mm_projector','aligner','image_')):return 'vision'
 if 'engram.embed.' in name:return 'host'
 if re.search(r'(^|\.)(embed_tokens|embed)\.weight$',name):return 'embed'
 if re.search(r'(^|\.)(lm_head|head)\.weight$',name):return 'head'
 if '.experts.' in name:return 'expert'
 if '.shared_experts.' in name:return 'shared'
 if '.gate.' in name or 'routed_expert_' in name or 'norm' in name:return 'rep'
 if '.indexer.' in name:return 'index'
 if '.self_attn.' in name or '.attn.' in name:
  if re.search(r'\.(o_proj|wo_a|wo_b)\.',name):return 'out'
  if re.search(r'\.(f_a_proj|wq_a|wkv|kv_a_proj_with_mqa|q_a_proj|compressor)\.',name):return 'rep'
  return 'att'
 if '.mlp.' in name:return 'dense'
 return 'rep'
def summarize(i,L):
 root=Path(sys.argv[1],str(i))
 index=json.loads((root/'index').read_bytes())
 wm=index['weight_map']
 shards=sorted(set(wm.values()))
 groups={};total=0;dtypes=Counter();count=len(wm)
 for shard in shards:
  data=json.loads((root/(shard+'.json')).read_bytes())
  for name,v in data.items():
   if name=='__metadata__':continue
   assert wm.pop(name)==shard
   match=re.search(r'(?:^|\.)layers\.(\d+)\.',name)
   layer=int(match[1]) if match else L if name.startswith('mtp.') else -1
   key=category(name)
   if layer<0:layer=0 if key in ('vision','embed') else L-1
   group=groups.setdefault(str(layer),{}).setdefault(key,[0,0,0,0])
   start,end=v['data_offsets'];dt=v['dtype']
   scale=name.endswith(('.scale','.weight_scale','.weight_scale_inv'))
   size=end-start; dtypes[dt]+=size;total+=size
   numel=math.prod(v['shape'])*(2 if key=='expert' and dt in ('U8','I8') else 1)
   group[0]+=size;group[1]+=0 if scale or dt=='I64' else numel;group[2]+=size if scale else 0;group[3]+=1
 assert not wm
 print(i,len(shards),count,total,index['metadata']['total_size'],sum(v[1] for k,d in groups.items() if int(k)<L for n,v in d.items() if n not in ('vision','host')),flush=True)
 return dict(count=count,shards=len(shards),bytes=total,types=dtypes,layers=groups)
records=[summarize(i,L) for i,L in enumerate([93,61,43,78])]
Path('weights.js').write_text('// [storage bytes, logical elements, quantization scale bytes, tensor count]\nconst inventory='+json.dumps(records,separators=(',',':'))+';\n')
