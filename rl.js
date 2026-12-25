// Sequential RL schedule. Keep each phase on its own device pool.
defaults.rl={sleepExtra:0,safety:10,refBytes:2,rewardBytes:2,criticBytes:16,actorExtra:0,backend:'mega',algorithm:'GRPO',placement:'shared',prompts:256,samples:8,prompt:6144,out:2048,copies:1,ref:'offload',criticB:7,rewardB:0,auxShard:8,auxWork:0,bucket:1,util:.7,profile:0,cacheBudget:0,paramOff:false,optimOff:true,rollIdle:'sleep',buffer:'device',gradStay:false,syncOff:true};
function reinforcement(m,r,profiles=defaults){
 const shared=r.placement==='shared',mega=r.backend==='mega',ppo=r.algorithm==='PPO';
 const seq=r.prompt+r.out,samples=r.prompts*r.samples;
 const t={...profiles[r.backend],prompt:r.prompt,out:r.out,seq},u={...profiles.infer,input:r.prompt,seq,os:shared?t.os:profiles.infer.os,cap:shared?profiles[r.backend].cap:profiles.infer.cap,
  budgetMode:'auto',util:r.util,cacheBudget:r.cacheBudget,profileNonKV:r.profile};
 const train=estimate(r.backend,m,t);
 if(train.err)return {err:'训练配置 · '+train.err};
 const unit=u.dp*u.tp*u.pp,copies=shared?t.P/unit:r.copies;
 if(!Number.isInteger(copies)||copies<1)return {err:'共卡布局要求训练总卡数 '+t.P+' 能被每个推理实例的 '+unit+' 卡（TP × DP × PP）整除。请修改并行配置或选择异卡。'};
 if((ppo||r.rewardB>0)&&t.P%r.auxShard)return {err:'辅助模型分片数必须整除训练池卡数。'};
 const concurrent=Math.min(u.bs,Math.ceil(samples/copies));
 const roll=inference(m,{...u,bs:concurrent});
 if(roll.err)return {err:'推理配置 · '+roll.err};
 const reference=r.ref==='none'?null:estimate(r.backend,m,{...t,precision:r.refBytes===4?'full':'bf',cpu:r.ref==='cpu',entropy:false});
 if(reference?.err)return {err:'参考策略 · '+reference.err};
 const run=stage=>schedule(m,r,t,u,stage,roll,{shared,mega,ppo,seq,samples,unit,copies,concurrent,reference:reference?.pipeline?.[stage.stage-1]||reference});
 if(!train.pipeline)return run(train);
 const variants=train.pipeline.map(run);
 const best=variants.reduce((a,b)=>a.pct>=b.pct?a:b);
 const rows=best.rows.map((_,i)=>variants.map(v=>v.rows[i]).reduce((a,b)=>a.total>=b.total?a:b));
 const pools=best.pools.map(p=>rows.filter(x=>x.pool===p.pool).reduce((a,b)=>a.total>=b.total?a:b));
 const plans=poolPlans(variants.flatMap(v=>v.rows),r.safety);
 return {...best,train,rows:rows.map((p,i)=>({...p,theory:Math.max(...variants.map(v=>v.rows[i].theory))})),pools,impactStage:best.train.stage,actorRaw:Math.max(...variants.map(v=>v.actorRaw)),
  theory:plans.find(p=>p.pool===best.peakPool).theory,poolPlans:plans};
}
function poolPlans(rows,safety){
 return [...new Set(rows.map(x=>x.pool))].map(pool=>{
  const phases=rows.filter(x=>x.pool===pool),peak=biggest(phases);
  return {pool,cap:peak.cap,theory:Math.max(...phases.map(x=>x.theory)),total:peak.total,recommended:peak.total*(1+safety/100)};
 });
}
function schedule(m,r,t,u,train,roll,{shared,mega,ppo,seq,samples,reference,unit,copies,concurrent}){
 const rows=[],trainPool=shared?'共卡':'训练池',rollPool=shared?'共卡':'推理池';
 const chunk=t.chunk||t.mb,dp=(mega?t.P/t.tp/t.pp:t.P)/t.cp;
 const weight=train.parts[0].g,grad=train.parts[1].g,adam=train.parts[2].g,trainRT=train.env;
 const inferRT=roll.runtime+u.reserve;
 // Remove only the shared device system allocation. Other runtime pools coexist.
 const rt=shared?trainRT+inferRT-t.os:trainRT;
 const idleWeights=r.paramOff?0:weight;
 const idleAdam=r.optimOff?0:adam;
 const idleGrad=r.gradStay?grad:0;
 const resident=weight+adam+idleGrad;
 const scoreW=r.rewardB*1e9*r.rewardBytes/r.auxShard/Gi;
 const valueW=ppo?r.criticB*1e9/r.auxShard/Gi:0;
 const aux=scoreW+valueW*(r.criticBytes-4);
 const refW=reference?reference.state[0].g:0;
 const refIdle=r.ref==='keep'?refW+reference.table*8/Gi:0;
 const tokenBytes=4+4+4; // int32 tokens, position, mask
 const responseBytes=4*(3+ +(r.ref!=='none')+2* +ppo);
 const trBytes=seq*tokenBytes+r.out*responseBytes;
 const trajectory=(r.buffer==='device'?Math.ceil(samples/dp):chunk)*trBytes/Gi;
 const phases=roll.stages.flatMap(x=>x.phases);
 const rollW=Math.max(...roll.stages.map(x=>x.weight));
 const parked=shared?(r.rollIdle==='live'?Math.max(...phases.map(x=>x.weight+x.cacheG)):r.rollIdle==='weights'?rollW:0):0;
 const keepKV=r.rollIdle==='live'&&shared;
 const syncTarget=keepKV?parked:rollW;
 const idleTheory=keepKV?Math.max(...phases.map(x=>x.weight+x.demand)):parked;
 const full=train.fullState;
 const impact=[
  ['参数分片',full.weight,weight,shared?idleWeights:null],
  ['梯度分片',full.grad,grad,shared?idleGrad:null],
  ['Adam 与主副本',full.adam,adam,shared?idleAdam:null]
 ];
 const stageOff=full.weight+full.grad+full.adam-weight-grad-adam;
 const sampleOff=shared?weight+adam-idleWeights-idleAdam:0;

 function add(name,pool,parts,theory=theoretical(parts)){
  const cap=pool==='推理池'?u.cap:t.cap;
  if(train.table&&pool===trainPool&&name!=='Actor 更新'){parts.push(...frozen(train.table));theory+=train.table*8/Gi}
  const total=totalOf(parts);
  rows.push({name,pool,trainStage:pool==='推理池'?null:train.stage,parts,cap,total,theory,pct:total/cap*100,free:cap-total});
 }
 const actor=(g,msg)=>item('Actor 状态',g,msg);
 const buf=item('轨迹数据',trajectory,'每条 '+trBytes+' B。序列 '+seq+' × 12 B（token、位置与掩码），回复 '+r.out+' × '+responseBytes+' B（logprob、奖励、优势及可选参考与价值项）。按 '+(r.buffer==='device'?'每个训练 DP 副本的样本数':'单个前向批量')+' 计算。');
 const helper=(g=refIdle+aux)=>item('辅助模型',g,'参考策略按 Actor 同拓扑独立精度分片。奖励权重 '+scoreW.toFixed(3)+' GiB；Critic 常驻参数及优化器 '+(valueW*(r.criticBytes-4)).toFixed(3)+' GiB。');
 const base=overhead('通信与运行时',rt,'训练 '+trainRT.toFixed(4)+' GiB。'+(shared?'推理 '+inferRT.toFixed(4)+' GiB，扣除一次设备系统 '+t.os+' GiB。':'独立卡池。'));
 const frozen=table=>table?[item('哈希路由表',table*8/Gi,'Actor 的只读路由表。')]:[];
 const sync=overhead('同步临时区',r.bucket,'权重传输、重排或量化的单卡临时峰值。');
 const dest=item('推理目标权重',syncTarget,'同步期间保留目标权重。选择全驻留时还包含已有 KV。');
 const trainSet=[actor(resident-(r.syncOff?adam:0),r.syncOff?'同步前已卸载 Adam，保留权重和可选的持久梯度。':'权重 + 设备上 Adam + 可选的持久梯度。'),helper(),buf,base];
 const load=[item('加载推理权重',rollW,'初始化分配权重时尚未建缓存池。若此项已超限，降低利用率不能解决权重加载 OOM。')];
 if(shared)load.push(actor(idleWeights+idleAdam+idleGrad,'按采样期驻留状态估计。'),helper(),base);
 else load.push(overhead('推理运行时',inferRT,'按图和通信预留保守估算。'));
 add('引擎加载',rollPool,load);
 if(shared)add('权重同步',trainPool,[...trainSet,dest,sync],theoretical(trainSet)+(keepKV?idleTheory:rollW));
 else{
  add('同步发送',trainPool,[...trainSet,sync]);
  add('同步接收',rollPool,[dest,sync,overhead('推理运行时',inferRT,'推理通信、图、系统与额外预留。')]);
 }
 for(const name of ['Prefill','Decode']){
  const p=phases.filter(x=>x.name===name).reduce((a,b)=>a.total>=b.total?a:b);
  const extra=shared?[actor(idleWeights+idleAdam+idleGrad,'采样期驻留状态。'),helper(),buf,overhead('共卡训练运行时',trainRT-t.os,'训练进程与通信缓冲。系统已由推理引擎计算。')]:[];
  const demand=Math.max(...phases.filter(x=>x.name===name).map(x=>x.theory));
  add(name,rollPool,[...p.parts,...extra],demand+theoretical(extra));
 }
 const sleeping=item('推理驻留',parked,'训练期按休眠策略保留推理权重及已分配缓存，异卡为 0。');
 const sleepParts=[sleeping];
 if(shared&&r.rollIdle==='sleep'&&r.sleepExtra)sleepParts.push(overhead('休眠残留',r.sleepExtra,'仅计休眠后未被图、通信、框架与分配器覆盖的设备占用。'));
 const common=[actor(resident-(r.optimOff?adam:0),'Actor 权重、打分时保留的优化器与梯度。'),buf,base,...sleepParts];
 const scoreParts=(model,extras)=>{
  const parts=[...extras,...model.score.parts];
  return [parts,theoretical(extras)-parked+idleTheory+Math.max(...model.scoring.map(x=>x.theory))];
 };
 add('旧策略打分',trainPool,...scoreParts(train,[...common,helper()]));
 if(reference)add('参考策略打分',trainPool,...scoreParts(reference,[actor((r.paramOff?0:weight)+idleAdam+idleGrad,'参考打分时按非活动期策略卸载 Actor。'),buf,base,...sleepParts,helper(aux+refW),...frozen(reference.table)]));
 if(scoreW)add('奖励打分',trainPool,[...common,helper(),overhead('奖励工作区',r.auxWork,'奖励模型前向峰值预留。')],theoretical(common)+helper().g-parked+idleTheory);
 if(ppo)add('Critic 更新',trainPool,[...common,helper(),item('Critic 梯度',valueW*4,'按 FP32 梯度分片。'),overhead('Critic 工作区',r.auxWork,'价值模型激活、聚合和临时工作区。')],theoretical(common)+helper().g+valueW*4-parked+idleTheory);
 const actorRaw=train.actorAllocated;
 const additions=[helper(),buf,...sleepParts,...(shared?[overhead('共卡推理运行时',inferRT-t.os,'推理框架、图、通信与额外驻留。设备系统已在训练中计入。')]:[]),
  ...(r.actorExtra?[overhead('额外更新预留',r.actorExtra,'用户单独指定的更新期工作区。')]:[])];
 add('Actor 更新',trainPool,[...train.parts,...additions],train.theory+theoretical(additions)-parked+idleTheory);
 const peak=rows.reduce((a,b)=>a.pct>=b.pct?a:b);
 const pools=[...new Set(rows.map(x=>x.pool))].map(pool=>rows.filter(x=>x.pool===pool).reduce((a,b)=>a.total>=b.total?a:b));
 const notes=['串行执行，按各阶段同时驻留的组件求和。'+(shared?'共卡按最重训练和推理分片重合保守估算，运行时只扣一次系统预留。':'异卡分别比较两个卡池的峰值，顶部显示容量占比最高的一侧。')+' 未模拟异步重叠、主机内存或传输带宽。',...train.notes];
 if(u.graphs&&!u.graphMB&&!u.graphGiB)notes.push('未指定 ACLGraph 显存，暂未计入图开销。');
 if(r.profile&&!r.cacheBudget)notes.push('非 KV 总量已手动指定。修改序列长度后该值保持不变，请确认它仍适用于当前负载。');
 if(roll.blocked||roll.limited)notes.unshift(...roll.notes.slice(0,1));
 if(t.cpu)notes.push('FSDP2 CPUOffloadPolicy 优先，分片已转移到主机，不再重复扣除 param_offload 和 optimizer_offload。聚合和规约仍在 NPU 上完成。');
 if(samples%dp)notes.push('真实轨迹不能均分给 '+dp+' 个训练数据组。请核对动态批量、补齐和框架的整除约束。');
 return finish(peak.parts,peak.cap,peak.pool+' · '+peak.name+' · '+r.algorithm,shared?t.P:t.P+unit*copies,notes,{peakName:peak.name,peakPool:peak.pool,theory:Math.max(...rows.filter(x=>x.pool===peak.pool).map(x=>x.theory)),poolPlans:poolPlans(rows,r.safety),actorRaw,impact,stageOff,sampleOff,parked,dp,cp:t.cp,blocked:roll.blocked,limited:roll.limited,rows,pools,copies,unit,samples,concurrent,waves:Math.ceil(samples/(concurrent*copies)),train,roll,trainingCards:t.P,rolloutCards:unit*copies,shared},r.safety);
}
