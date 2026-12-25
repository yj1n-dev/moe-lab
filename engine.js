const Gi=2**30, models=[
 // repo, display, layers, dense, hidden, expert width, intermediate, experts, k, heads, vocab, nominal B, active B, architecture
 ['Kimi-K3','Kimi K3',93,1,7168,3584,3072,896,16,96,163840,2800,104,'KDA + Gated MLA'],
 ['DeepSeek-V4-Pro','DeepSeek V4 Pro',61,0,7168,7168,3072,384,6,128,129280,1600,49,'CSA + HCA'],
 ['DeepSeek-V4-Flash','DeepSeek V4 Flash',43,0,4096,4096,2048,256,6,64,129280,284,13,'CSA + HCA'],
 ['GLM-5.2','GLM-5.2',78,3,6144,6144,2048,256,8,64,154880,743,41,'MLA + 共享索引'],
].map(([repo,name,L,dense,H,R,I,E,K,heads,V,size,active,arch],id)=>{
 const expert=3*R*I*E, X=expert*(L-dense),N=Object.entries(inventory[id].layers).reduce((total,[layer,groups])=>total+(+layer<L?Object.entries(groups).reduce((sub,[k,v])=>sub+(['host','vision'].includes(k)?0:v[1]),0):0),0),D=N-X;
 return {...architectures[id],id,repo,name,L,dense,H,R,I,E,K,heads,V,size,active,arch,expert,X,D,N:X+D,max:1048576,url:'https://huggingface.co/'+(id===3?'zai-org/':id?'deepseek-ai/':'moonshotai/')+repo};
});
const commonDefaults={safety:10,reusedDomains:0,domains:0,allocator:0,os:4.25};
const trainDefaults={...commonDefaults,hotTokens:0,routePad:0,moeWorkspace:0,vocabWorkspace:0,routeRows:0,eagerAttn:false,entropy:false,entropyChunk:2048,situ:1024,fused:true,workspace:0,gradBucket:0,paramBucket:0,overlap:false,precision:'bf',grad:2,master:'fp32',moment:'fp32',trainVision:false,cp:1,cpu:false,P:1024,cap:64,mb:1,hccl:200,runtime:2,rec:true,mtp:0};
const defaults={
 mega:{...trainDefaults,grad:4,swap:false,swapTimes:16,routeRows:0,etp:1,sp:true,distOpt:true,trainLayout:'',offloadPct:100,microSteps:1,tp:8,pp:8,ep:64,prompt:6144,out:2048,adam:false,entropy:false},
 fsdp:{...trainDefaults,precision:'fp32',grad:4,master:'none',ep:8,fs:0,efsdp:0,adam:false,seq:8192,chunk:0,wrap:'experts',prefetch:1,dimPad:true,copyBuffers:true,streamOverlap:false,offload:false,gmm:true,groups:1,reshard:true},
 infer:{...commonDefaults,zeroBytes:0,dequant:false,graphMB:0,mcEnabled:true,routeRows:0,budgetMode:"demand",initFree:0,graphGiB:0,util:.9,cap:64,tp:16,dp:4,pp:1,seq:32768,bs:16,tokens:4096,weight:'native',ep:0,att:0,shared:0,embed:0,head:0,outTP:0,block:128,input:8192,reserve:0,work:0,os:4.25,commMB:200,vision:false,layout:'',pool:'live',kv:'bf16_fp16',idx:'fp8_int8',scaleBytes:2,groupSize:128,scope:'linear',mc:0,cacheBudget:0,graphs:10,cann:2,state:4}
};

function estimate(mode,m,s,profiles){
 if(mode==='mega')return megatronEstimate(m,s);
 if(mode==='infer')return inference(m,s);
 if(mode==='rl')return reinforcement(m,s,profiles);
 const {L,H,R,E,I,K,V,heads,X,D,expert}=m;
 const {cap,P,mb,ep}=s;
 const notes=[];
 const error=err=>({err,parts:[]});
 const seq=s.seq;
 if(!seq||seq>m.max)return error('序列总长须在 1 至 '+m.max.toLocaleString()+' tokens 之间。');
 const extra=s.mtp||0,prec=trainingPrecision(m,s),{grad,act,compute,opt}=prec;
 const cpu=s.cpu,cp=s.cp;
 const dataRanks=P;
 if(dataRanks%cp||heads%cp)return error('CP 必须整除训练数据并行规模 '+dataRanks+' 和注意力头数 '+heads+'。');
 const nonExpert=(D-2*V*H)/L;
 const trunk=D+extra*nonExpert+prec.vision,routed=X+extra*expert,N=trunk+routed;
 const fs=s.fs||P,ef=s.efsdp||P/ep;
 if((P%ep||E%ep))return error('EP 必须同时整除总卡数和每层路由专家数 '+E+'。');
 if((P%fs||P%(ep*ef)))return error('稠密分片数 FSDP 和 EP × EFSDP 都必须整除总卡数。当前 EP 下 EFSDP 最大为 '+P/ep+'。');
 if(extra)notes.push('MTP 按附加 MoE 层近似，共享词表。');
 if(prec.native)notes.push('原始精度表示压缩权重驻留并按层展开计算，需要专用训练内核。梯度和优化器仍按完整逻辑参数计算。');
 if(cpu)notes.push('CPU Offload 将参数、梯度和优化器分片放在主机上，设备计入当前聚合与规约工作区。');
 const shards=[['非路由',trunk,fs,P/fs,prec.dense],['路由专家',routed,ep*ef,P/(ep*ef),prec.expert]];
 const sharding=shards.map(([key,count,div,replicas,b])=>[key,div,replicas,cpu?0:count/div*b/Gi,cpu?0:count/div*grad/Gi,cpu||s.adam?0:count/div*opt/Gi]);
 const fullState=shards.reduce((a,[,count,div,,b])=>{
  a.weight+=count/div*b/Gi;a.grad+=count/div*grad/Gi;a.adam+=count/div*opt/Gi;return a;
 },{weight:0,grad:0,adam:0});
 const local=trunk/fs+routed/(ep*ef);
 const groups=s.wrap==='layer'?1:s.groups;
 if(s.chunk>mb)return error('分块批量不能大于微批量。');
 if((E/ep)%groups)return error('本地专家数必须能被分组数整除。');
 const localTokens=Math.ceil(seq/cp)*(s.chunk||mb);
 const gatherPlan=fsdpWindows(m,s,fs,ef,groups,prec);
 const state=stateItems(fullState,prec,cpu?0:1,cpu||s.adam?0:1,
  '非路由 '+trunk+' ÷ '+fs+'，专家 '+routed+' ÷ '+(ep*ef)+'。',local);
 const domains=+(fs>1)+ +(ep>1)+ +(cp>1)+ +(ef>1&&ef!==fs);
 return trainingStage(m,s,{state,fullState,sharding,local,localTokens,prec,notes,seq,
  split:'FSDP '+fs+' · EP '+ep+' × EFSDP '+ef+' · CP '+cp,first:0,end:L,depth:L,mtp:extra,
  tp:1,etp:1,inflight:1,domains,gatherPlan,dataGroups:P/cp,table:0,swap:0});
}

// No measured data enters this counterfactual. One token can select each
// local expert at most once, and at most K experts across the entire mesh.
function routingStress(mode,m,profiles,baseline){
 const key=mode==='rl'?profiles.rl.backend:mode;
 if(!['mega','fsdp'].includes(key)||baseline.err)return null;
 const t=profiles[key],train=baseline.train||baseline;
 const stages=train.pipeline||[train];
 if(t.routePad)return null;
 const bound=Math.max(...stages.map(x=>x.rowBound));
 const rows=Math.max(...stages.map(x=>x.routeRows));
 if(bound<=rows)return null;
 const altered={...profiles,[key]:{...t,routeRows:bound,routePad:0,hotTokens:0}};
 const result=estimate(mode,m,altered[mode],altered);
 const compare=x=>mode==='rl'?x.rows.find(p=>p.name==='Actor 更新').total:x.total;
 const forward=x=>mode==='rl'?x.rows.find(p=>p.name==='旧策略打分').total:null;
 return {rows,bound,normal:compare(baseline),stress:compare(result),score:forward(baseline),scoreStress:forward(result),cap:t.cap};
}
