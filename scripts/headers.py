import os,sys,struct,json,concurrent.futures as cf,subprocess,time,re
from pathlib import Path
models=['moonshotai/Kimi-K3','deepseek-ai/DeepSeek-V4-Pro','deepseek-ai/DeepSeek-V4-Flash','ZhipuAI/GLM-5.2']
def fetch(i,name,n=0):
 url='https://modelscope.cn/models/'+models[i]+'/resolve/master/'+name
 args=['curl','-fLsS','--connect-timeout','10','--max-time','100','--retry','2','--max-filesize',str(max(n,4096) if n else 80000000)]
 if n: args+=['--range','0-'+str(n-1)]
 return subprocess.check_output(args+[url])
def index(i):
 p=Path('headers',str(i));p.mkdir(exist_ok=True,parents=True)
 f=p/'index'
 try:
  if not f.exists():f.write_bytes(fetch(i,'model.safetensors.index.json'))
  data=json.loads(f.read_bytes());names=sorted(set(data['weight_map'].values()))
  print(i,len(names),data.get('metadata',{}).get('total_size'),names[:2],flush=True)
  return [(i,name) for name in names]
 except Exception as e: print(i,e,flush=True);return []
def header(task):
 i,name=task
 if not re.match(r'^[a-zA-Z0-9_.-]+\.safetensors$',name):return
 f=Path('headers',str(i),name+'.json')
 if f.exists():return
 try:
  length=struct.unpack('<Q',fetch(i,name,8))[0]
  if length>25000000:raise Exception('length')
  b=fetch(i,name,length+8)[8:]; json.loads(b);f.write_bytes(b)
 except Exception as e:print('ERROR',task,e,flush=True)
with cf.ThreadPoolExecutor(10) as pool:
 lists=list(pool.map(index,range(len(models))))
 tasks=[t for l in lists for t in l]
 list(pool.map(header,tasks))
