// Non-interleaved PP. E and L stay on the first and last stage respectively.
function pipelineLayers(total,pp,input){
 const raw=input.trim();
 if(!raw)return Array.from({length:pp},(_,i)=>Math.floor(total/pp)+ +(i<total%pp));
 const compact=raw.replace(/\s/g,'');
 let counts;
 if(/^[\d,，\s]+$/.test(raw))counts=raw.split(/[,，\s]+/).map(Number);
 else{
  const segments=compact.replace(/^E/,'').replace(/L$/,'').split('|');
  if(!segments.every(v=>/^t+(?:\*\d+)?$/.test(v)))return null;
  counts=segments.map(v=>{const [t,n]=v.split('*');return t.length*Number(n||1)});
 }
 return counts.length===pp&&counts.every(n=>Number.isInteger(n)&&n>0)&&counts.reduce((a,b)=>a+b,0)===total?counts:null;
}
function megatronEstimate(m,s){
 const {P,tp,pp,ep,etp,cp,mb,cap}=s,seq=s.prompt+s.out;
 const error=err=>({err,parts:[]});
 if(!(seq>0&&seq<=m.max))return error('序列总长须在 1 至 '+m.max.toLocaleString()+' tokens 之间。');
 if(pp>m.L)return error('PP 不能超过主干层数。');
 if(m.heads%tp||m.H%tp)return error('TP 须整除注意力头数和隐藏维度。');
 if(m.E%ep||m.I%etp)return error('EP 须整除路由专家数，ETP 须整除专家中间维度。');
 if(P%(tp*pp*cp)||P%(ep*etp*pp))return error('训练总卡数须同时被 TP × PP × CP 和 EP × ETP × PP 整除。');
 const plan=pipelineLayers(m.L,pp,s.trainLayout);
 if(!plan)return error('流水线需要 '+pp+' 个正整数，合计须为完整主干的 '+m.L+' 层。可填逗号分隔的层数或 Et*…|t*…L。');
 const prec=trainingPrecision(m,s),notes=[],denseRanks=P/tp/pp,expertRanks=P/ep/etp/pp;
 const dp=denseRanks/cp,localTokens=Math.ceil(seq/cp)*mb;
 const shards=s.distOpt?[denseRanks,expertRanks]:[1,1];
 const comm=+(denseRanks>1)+ +(tp>1)+ +(pp>1)+ +(cp>1)+ +(ep>1)+ +(etp>1&&etp!==tp);

 let start=0;
 const pipeline=plan.map((depth,idx)=>{
  const first=start,end=start+=depth,last=end===m.L;
  let routed=0,dense=0,table=0,replica=0;
  for(let i=first;i<end;i++){
   const layer=inventory[m.id].layers[i];
   for(const [key,v] of Object.entries(layer)){
    if(key==='host'||(key==='vision'&&!s.trainVision))continue;
    if(key==='expert'){routed+=v[1]/ep/etp;continue}
    // Low-rank projections, norms, router and the DSA indexer are replicated.
    if(['rep','index','vision'].includes(key))replica+=v[1];
    else dense+=v[1]/tp;
   }
   // Router correction bias is a non-trainable buffer. V4 hash layers use
   // an integer token-to-expert table instead of a learned correction.
   if(m.hashLayers&&i<m.hashLayers)table+=m.V*m.K;
   else if(m.correction&&i>=m.dense)replica-=m.E;
  }
  const mtp=last?s.mtp:0;
  if(mtp){dense+=mtp*(m.D-2*m.V*m.H)/m.L/tp;routed+=mtp*m.expert/ep/etp}
  dense+=replica;
  const local=dense+routed;
  const fullState={weight:(dense*prec.dense+routed*prec.expert)/Gi,grad:local*prec.grad/Gi,
   adam:(dense/shards[0]+routed/shards[1])*prec.opt/Gi};
  const state=stateItems(fullState,prec,1,s.swap?0:s.adam?1-s.offloadPct/100:1,
   '稠密 '+dense+'（含复制 '+replica+'），专家 '+routed+'。优化器分别 ÷ '+shards[0]+' 和 '+shards[1]+'。',dense/shards[0]+routed/shards[1]);
  if(table)state.push(item('哈希路由表',table*8/Gi,table+' × INT64，只读。'));
  const swap=s.swap?fullState.adam*Math.min(1,(s.overlap?2:1)/s.swapTimes):0;
  return trainingStage(m,s,{stage:idx+1,first,end,depth,local,dense,routed,replica,table,prec,fullState,localTokens,dataGroups:dp,
   swap,state,notes,seq,mtp,tp,etp,domains:comm,inflight:Math.min(s.microSteps,pp-idx),sharding:[],
   split:'PP '+(idx+1)+' / '+pp+' · DP '+dp+' · CP '+cp+' · 专家副本 '+expertRanks});
 });
 if(s.swap)notes.push('MindSpeed Swap Optimizer 将主副本和矩转到主机。分批传输按所选重叠策略估算，未计入初始化可能产生的整份状态峰值。');
 if(!s.routeRows&&!s.hotTokens&&!s.routePad)notes.push('路由按均匀分配估算。热点专家、填充和批次差异会推高反向峰值，可在峰值路由行数中指定更高负载。');
 if(s.mtp)notes.push('MTP 附加到末段，按平均 MoE 层近似。');
 if(m.id===0)notes.push('Kimi K3 的 Megatron 切分属于架构估算，实际部署请核对分片和算子实现。');
 notes.push('按非交错流水线逐段计算。路由、归一化、低秩输入与索引器按复制估算，其他投影按 TP 切分。实现不同会改变本地参数量。');
 notes.push('比较整卡容量时取所有流水段的最高值。单个进程的 allocated 或 reserved 仅代表其统计范围。');
 const peak=pipeline.reduce((a,b)=>a.total>=b.total?a:b);
 return {...peak,pipeline,theory:Math.max(...pipeline.map(x=>x.theory))};
}
