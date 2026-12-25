// All component math is in bytes until conversion to the public GiB report.
const moduleNames={expert:'路由专家',shared:'共享专家',att:'注意力 QKV',out:'注意力输出',index:'索引器',dense:'稠密 FFN',rep:'路由、低秩投影、归一化等',embed:'Embedding',head:'LM Head',vision:'视觉模块',host:'主机张量'};
const sumBy=(a,key)=>a.reduce((sum,v)=>sum+v[key],0);
function cache(m,s,start=0,end=m.L){
 const n=Math.ceil(s.bs/s.dp),tp=s.att||s.tp;
 if(m.attention==='hybrid'){
  const precision=KV_MODEL_DATA.precision_options.find(x=>x.id===s.kv);
  let mla=0;
  for(let i=start;i<end;i++)if(attentionShape(m,i)==='Gated MLA')mla++;
  const kv=n*mla*s.seq*576*precision.bytes_per_element;
  const st=n*(end-start-mla)*96/tp*(128*128*s.state+3*128*3*2);
  return [kv,st];
 }
 if(m.attention==='dsa'){
  const bytes=(options,key)=>options.find(x=>x.id===key).bytes_per_element;
  let tokens=(end-start)*s.seq,idxTokens=0;
  for(let i=start;i<end;i++){
   if(attentionShape(m,i)==='MLA + DSA')idxTokens+=s.seq;

  }
  return [n*tokens*576*bytes(KV_MODEL_DATA.precision_options,s.kv),n*idxTokens*128*bytes(KV_MODEL_DATA.indexer_precision_options,s.idx)];
 }
 const base=KV_MODEL_DATA.models.find(x=>x.id===m.repo.toLowerCase());
 const fields={...base.fields,num_hidden_layers:end-start};
 if(fields.compress_ratios)fields.compress_ratios=fields.compress_ratios.slice(start,end);
 delete fields.indexer_fixed_precision_id;
 const calc=KVCacheCalculator.calculate({...base,fields},{tokens:s.seq,sequences:n,precision:s.kv,indexerPrecision:s.idx,tensorParallel:tp},{precisionOptions:KV_MODEL_DATA.precision_options,indexerPrecisionOptions:KV_MODEL_DATA.indexer_precision_options});
 const result=[0,0];
 for(const g of calc.cacheGroups)result[+(g.role==='indexer')]+=g.perDeviceBytes;
 return result;
}
function stageWeights(m,s,start,end){
 const rows={},tp=s.tp,precision=inferPrecision(s);
 const div={expert:s.ep||s.tp*s.dp,att:s.att||tp,index:s.att||tp,out:s.outTP||tp,shared:s.shared||tp,embed:s.embed||tp,head:s.head||tp,dense:tp};
 for(let i=start;i<end;i++){
  let expand=0;
  for(const [key,[bytes,count,scales,tensors]] of Object.entries(inventory[m.id].layers[i])){
   if(key==='host'||(key==='vision'&&!s.vision))continue;
   const shard=div[key]||1;
   const item=rows[key]??={name:moduleNames[key],shard,raw:0,g:0,scale:0,zero:0,tensors:0};
   const native=s.weight==='native'||['rep','vision','host'].includes(key);
   const reduced=s.scope==='expert'?key==='expert':s.scope==='all'||!['embed','head'].includes(key);
   const b=s.weight==='mixed'?(key==='expert'?.5:2):reduced?precision.w:2;
   // Scale counts are approximated on the aggregate logical element count.
   const quant=native?scales:b===.5?Math.ceil(count/s.groupSize)*s.scaleBytes:b===1?Math.ceil(count/16384)*4:0;
   const zero=native||b>=2?0:Math.ceil(count/(b===.5?s.groupSize:16384))*s.zeroBytes;
   if((native&&bytes<2*count)||(!native&&b<2))expand+=count*2/shard/Gi;
   item.zero+=zero/shard/Gi;
   item.raw+=bytes/Gi;
   item.g+=(native?bytes:b*count+quant+zero)/shard/Gi;
   item.scale+=quant/shard/Gi;item.tensors+=tensors;
  }
  if(s.dequant)rows.expand=Math.max(rows.expand||0,expand);
 }
 const expansion=rows.expand||0;delete rows.expand;
 const ordered=Object.values(rows).sort((a,b)=>b.g-a.g);
 ordered.expand=expansion;
 return ordered;
}
function inference(m,s){
 const {tp,dp,pp,cap,bs,seq,input,block}=s,{H,E,K}=m,ep=s.ep||tp*dp;
 if(input>seq||seq>m.max||input<1)return {err:'输入长度须在 1 至总上下文长度之间，总长度不能超过 '+m.max+'。'};
 if(E%ep||tp*dp%ep)return {err:'EP 必须同时整除路由专家数 '+E+' 和 TP × DP（'+tp*dp+'）。'};
 if([s.att,s.outTP,s.shared,s.embed,s.head].some(v=>v&&tp%v)||m.heads%(s.att||tp)||m.heads%(s.outTP||tp))return {err:'模块并行度需整除 TP，注意力和输出投影并行度还需整除 '+m.heads+' 个头。'};
 if(pp>m.L)return {err:'PP 不能超过 '+m.L+' 层。'};
 const plan=s.layout.trim()?s.layout.trim().split(/[,，\s]+/).map(Number):Array.from({length:pp},(_,i)=>Math.floor(m.L/pp)+ +(i<m.L%pp));
 if(plan.length!==pp||plan.some(x=>!Number.isInteger(x)||x<1)||plan.reduce((a,b)=>a+b,0)!==m.L)return {err:'请按 PP 顺序填写 '+pp+' 个正整数，合计 '+m.L+' 层，或留空自动分配。'};
 const automatic=!s.cacheBudget&&s.budgetMode==='auto';
 if(automatic&&!(s.util>0&&s.util<=1))return {err:'gpu_memory_utilization 须大于 0 且不超过 1。'};
 const n=Math.ceil(bs/dp),notes=[],stages=[],pad=t=>Math.ceil(t/block)*block;
 const dispatch=Math.ceil((Math.ceil(H*2/32)*32+64)/480)*512,combine=Math.ceil(H*2/512)*512;
 const rawDomains=s.domains||[tp,dp,ep,pp].filter(x=>x>1).length;
 const domains=Math.max(rawDomains?1:0,rawDomains-s.reusedDomains);
 const comm=domains*2*s.commMB/1024;
 const mc=s.mcEnabled&&ep>1?2*(s.mc||n)*(E*dispatch+K*combine)/Gi:0;
 const hccl=comm+mc,graph=s.graphGiB||s.graphs*s.graphMB/1024;
 const runtime=s.os+s.cann+s.allocator+hccl+graph;
 const rt=[overhead('HCCL 与 MC²',hccl,rawDomains+' 域，复用后 '+domains+' 域 × 2 × '+s.commMB+' MiB。MC² '+mc.toFixed(4)+' GiB，启用时按双缓冲 × '+(s.mc||n)+' 条 × ('+E+' × '+dispatch+' + '+K+' × '+combine+') B。'),
  overhead('系统与框架',s.os+s.cann+s.allocator,'系统 '+s.os+' + 推理框架 '+s.cann+' + 分配器空闲池 '+s.allocator+' GiB。'),
  overhead('ACLGraph',graph,s.graphGiB?'指定图总量。':s.graphs+' 张 × '+s.graphMB+' MiB。未指定时不估算图内存。'),
  overhead('其他驻留',s.reserve,'推理进程额外常驻资源。')];
 let start=0;
 for(const count of plan){
  const end=start+count,rows=stageWeights(m,s,start,end),weight=sumBy(rows,'g');
  const phases=[];
  for(const pre of [true,false]){
   const length=pad(pre&&s.pool==='live'?input:seq);
   const [kv,state]=cache(m,{...s,seq:length},start,end);
   const t=pre?Math.min(s.tokens,n*input):n;
   const {a}=inferPrecision(s);
   const ops=operators(m,s,{first:start,end,n:t,seq:pre?input:seq,tp:s.att||tp,b:2,source:t});
   const blocks=m.residualBlock?Math.ceil(end/m.residualBlock):0;
   const hidden=t*H*2/Gi;
   const history=blocks*hidden;
   if(blocks)ops.ops.push(op('AttnRes',[tensor('块残差历史',[t,blocks,H],2)]));
   const logits=end===m.L?4*n*Math.ceil(m.V/(s.head||tp))/Gi:0;
   const quant=a===1?t*(H+4)/Gi:0;
   const opWork=Math.max(logits,ops.peak.total+rows.expand+quant+history);
   const work=s.work+hidden+opWork;
   const demand=(kv+state)/Gi;
   const cacheG=s.cacheBudget||demand;
   const total=weight+cacheG+work+runtime+s.reserve;
   const theory=weight+demand+hidden+opWork;
   phases.push({demand,name:pre?'Prefill':'Decode',weight,cacheG,kv:kv/Gi,state:state/Gi,t,length,work,hidden,opWork,ops,quant,history,logits:logits,runtime,total,theory,start,end,stage:stages.length+1});
  }
  // A fixed pool is a physical allocation. Unserved demand is a scheduler constraint.
  const target=cap*s.util,profile=(Math.max(...phases.map(p=>p.work))+hccl+s.cann);
  const nonKV=s.profileNonKV||weight+profile,need=Math.max(...phases.map(p=>p.demand));
  const pool=s.cacheBudget||(automatic?Math.max(0,target-nonKV):null);
  const budget={target,nonKV,profile,need,pool,automatic,manual:s.cacheBudget>0,ratio:s.util,
   deficit:pool===null?0:Math.max(0,need-pool),blocked:automatic&&target<=nonKV};
  if(pool!==null)for(const p of phases){p.total+=pool-p.cacheG;p.cacheG=pool}
  stages.push({budget,rows,phases,weight,start,end,peak:Math.max(...phases.map(p=>p.total))});start=end;
 }
 const peak=stages.reduce((a,b)=>a.peak>=b.peak?a:b),p=peak.phases.reduce((a,b)=>a.total>=b.total?a:b);
 for(const stage of stages)for(const x of stage.phases){
  const active=Math.min(x.cacheG,x.demand);
  const detail=m.attention==='hybrid'?'MLA 每层每 token 576 元素，KDA 按本地头数 × (128² 状态与卷积历史)。':m.attention==='dsa'?'MLA 每层 576 元素，独立索引每层 128 元素。':'按压缩比、滑窗和索引分别计页。';
  const rows=stage.rows;
  x.parts=[item('模型权重',x.weight,'分片头按模块切分。含尺度 '+sumBy(rows,'scale').toFixed(4)+' GiB，零点 '+sumBy(rows,'zero').toFixed(4)+' GiB。'),
   item('缓存与状态',active,n+' 条 × '+x.length+' 个对齐 token。'+detail+' KV '+x.kv.toFixed(4)+' GiB，状态或索引 '+x.state.toFixed(4)+' GiB。按分池最多容纳的量计入运行峰值。'),
   overhead('缓存池空闲',x.cacheG-active,'实际分配池扣除已装入的缓存。'),
   item('推理张量',x.hidden+x.opWork,'残差 ['+x.t+' × '+H+'] × 2 B。取末位 logits '+x.logits.toFixed(4)+' GiB 与层算子的较大值。'+describe(x.ops.peak)+' 反量化展开 '+rows.expand.toFixed(4)+' GiB，块残差 '+x.history.toFixed(4)+' GiB，A8 输入及尺度 '+x.quant.toFixed(4)+' GiB。'),
   overhead('算子 Workspace',s.work,'独立测量的 CANN 临时区。'),...rt];
 }
 const parts=p.parts;
 const budgets=stages.map(x=>x.budget),budget=budgets.reduce((a,b)=>a.need+a.nonKV>=b.need+b.nonKV?a:b);
 const startupFailed=(s.budgetMode==='auto'||s.cacheBudget>0)&&s.initFree>0&&Math.min(s.initFree,s.cap)<s.cap*s.util;
 const blocked=startupFailed||budgets.some(v=>v.blocked),limited=budgets.some(v=>v.deficit>0);
 if(startupFailed)notes.push('启动时空闲显存低于容量 × 利用率，当前 vLLM-Ascend 可能在分池前拒绝初始化。');
 else if(blocked)notes.push('初始化预算不足以容纳非缓存项，无法按此比例创建可用缓存池。');
 else if(limited)notes.push('缓存需求超过池容量，可能抢占、重算或降低并发。阶段合计按池容量计，工作区仍按目标批次估算。');
 if(s.graphs&&!graph)notes.push('未填写图内存，运行峰值暂不含 ACLGraph。可填单图大小或指定总量。');
 if(m.attention==='dsa')notes.push('索引按独立层缓存。跨段复用和实际分配页取决于后端。');
 notes.push('按逻辑缓存需求计算理论峰值。自动或固定分池的运行峰值按实际池预算计算，无法容纳的需求不计为已分配量。');
 return finish(parts,cap,'PP '+p.stage+' · '+p.name+' · EP '+ep+' · 本地并发 '+n,tp*dp*pp,notes,
  {budgets,budget,blocked,limited,startupFailed,initFree:s.initFree,stages,peak:p,weightRows:peak.rows,runtime,rt,ops:p.ops.ops,
   theory:Math.max(...stages.flatMap(x=>x.phases.map(y=>y.theory)))},s.safety);
}
