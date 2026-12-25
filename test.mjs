// Run with Node.js after any changes to the estimation logic.
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import assert from 'node:assert/strict';
const sources=['vendor/calculator-core.js','vendor/models.js','weights.js','precision.js','tensors.js','engine.js','megatron.js','inference.js','rl.js','profiles.js'].map(file=>readFileSync(file,'utf8')).join('\n;\n');
const {models,defaults,estimate,cache,Gi,initialProfiles,compatibleProfiles,inventory,inferModes,trainModes,routingStress}=runInNewContext(sources+'\n;({models,defaults,estimate,cache,Gi,initialProfiles,compatibleProfiles,inventory,inferModes,trainModes,routingStress})',{structuredClone});
for (const m of models){
 for(const [mode,setting] of Object.entries(defaults)){
  const base=estimate(mode,m,setting);
  assert.ok(base.total>0 && Number.isFinite(base.total));
  assert.ok(Math.abs(base.total+base.free-base.cap)<1e-8);
  assert.ok(base.parts.every(x=>Number.isFinite(x.g)&&x.g>=0));
 }
 for(const kv of ['fp4_int4','fp8_int8','mxfp4','mxfp8','bf16_fp16']){
  assert.ok(cache(m,{...defaults.infer,kv,idx:kv}).every(Number.isFinite));
 }
}
const [kimi,pro,flash,glm52]=models;
assert.equal(kimi.X,2722740830208);
const {mega,fsdp,infer}=defaults;
assert.ok(estimate('mega',kimi,{...mega,P:12}).err);
assert.ok(estimate('mega',kimi,{...mega,tp:7}).err);
assert.ok(estimate('fsdp',kimi,{...fsdp,chunk:3}).err);
const peak=estimate('mega',kimi,mega);
const onCPU=estimate('mega',kimi,{...mega,adam:true});
for(const [i,x] of peak.pipeline.entries())assert.ok(Math.abs(x.total-onCPU.pipeline[i].total-x.fullState.adam)<1e-9);
const one={...infer,tp:8,bs:1,dp:1};
const [kv,state]=cache(kimi,one);
assert.equal(kv,24*576*one.seq*2);
assert.equal(cache(kimi,{...one,seq:one.seq*2})[1],state);
assert.equal(cache(kimi,{...one,tp:4})[1],state*2);
assert.equal(cache(pro,one)[0],267780096);
assert.equal(cache(flash,one)[0],187039744);
console.log('Verified all model presets, cache precision options, sharding and memory components.');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-7, a+' != '+b);
const fsA=estimate('fsdp',kimi,fsdp);
const fsB=estimate('fsdp',kimi,{...fsdp,ep:16});
const fsC=estimate('fsdp',kimi,{...fsdp,ep:16,efsdp:32});
close(fsA.parts[0].g,fsB.parts[0].g);
close(fsC.parts[0].g-fsB.parts[0].g,4*kimi.X/1024/Gi);
assert.ok(fsB.gather<fsA.gather);
assert.ok(estimate('fsdp',kimi,{...fsdp,efsdp:7}).err);
assert.ok(estimate('fsdp',kimi,{...fsdp,ep:3}).err);
assert.ok(estimate('fsdp',kimi,{...fsdp,fs:63}).err);
assert.ok(estimate('infer',kimi,{...infer,pp:2,layout:'90,2'}).err);
const shared=estimate('rl',kimi,defaults.rl);
assert.equal(shared.totalCards,mega.P);
assert.equal(shared.copies,16);
const cold=estimate('rl',kimi,{...defaults.rl,rollIdle:'live'});
assert.ok(cold.rows.at(-1).total>shared.rows.at(-1).total);
const split=estimate('rl',kimi,{...defaults.rl,placement:'separate',copies:2,algorithm:'PPO'});
assert.equal(split.totalCards,mega.P+128);
assert.equal(split.pools.length,2);
assert.ok(split.rows.some(x=>x.name.includes('Critic')));
assert.ok(!shared.rows.some(x=>x.name.includes('Critic')));
assert.ok(estimate('rl',kimi,defaults.rl,{...defaults,mega:{...mega,P:8,tp:1,pp:1,ep:8}}).err);
for (const m of models){
 const plain=estimate('infer',m,infer);
 for(const pp of [2,3,m.L]){
  const detail=estimate('infer',m,{...infer,pp});
  close(detail.stages.reduce((a,s)=>a+s.weight,0),plain.peak.weight);
  for(const i of [0,1])close(detail.stages.reduce((a,s)=>a+s.phases[i].cacheG,0),plain.stages[0].phases[i].cacheG);
  close(detail.total,Math.max(...detail.stages.map(s=>s.peak)));
 }
 for (const backend of ['fsdp','mega'])for(const placement of ['shared','separate'])for(const algorithm of ['PPO','GRPO']){
  const r=estimate('rl',m,{...defaults.rl,backend,placement,algorithm});
  close(r.pct,Math.max(...r.rows.map(x=>x.pct)));
  for(const p of r.rows)close(p.total,p.parts.reduce((a,x)=>a+x.g,0));
 }
}
console.log('Verified FSDP topology, PP stage conservation and all 32 RL scenarios.');
for(const m of models){
 for (const weight of Object.keys(inferModes)){
  const r=estimate('infer',m,{...infer,weight});
  assert.ok(r.total>0&&Number.isFinite(r.total));
  close(r.peak.weight,r.weightRows.reduce((x,y)=>x+y.g,0));
 }
 for (const mode of ['mega','fsdp'])for (const precision of Object.keys(trainModes)){
  const r=estimate(mode,m,{...defaults[mode],precision});
  assert.ok(Number.isFinite(r.total)&&r.total>0);
 }
}
const vs=weight=>estimate('infer',kimi,{...infer,weight});
assert.ok(vs('w4a8').peak.weight<vs('w8a8').peak.weight);
assert.ok(vs('w8a8').peak.weight<vs('bf').peak.weight);
assert.equal(vs('bf').peak.weight,vs('fp16').peak.weight);
assert.ok(estimate('fsdp',kimi,{...fsdp,precision:'native'}).parts[0].g<estimate('fsdp',kimi,{...fsdp,precision:'bf'}).parts[0].g);
assert.equal(estimate('fsdp',kimi,{...fsdp,cpu:true}).parts[0].g,0);
assert.equal(estimate('fsdp',kimi,{...fsdp,cp:3}).err!==undefined,true);
const scenario=initialProfiles(kimi);
scenario.fsdp.cp=8;Object.assign(scenario.rl,{prompts:28,samples:8,out:2048});
const field=estimate('rl',kimi,scenario.rl,scenario);
assert.equal(field.copies,2);assert.equal(field.samples,224);
assert.equal(field.totalCards,896);assert.ok(field.roll.peak.cacheG>0);
console.log('Verified precision profiles and field case regression checks.');
assert.equal(inventory.reduce((n,x)=>n+x.shards,0),488);
assert.equal(models.length,4);
for(const m of [glm52]){
 assert.ok(m.url.includes('/zai-org/'));
 assert.equal(cache(m,one)[1],21*128*one.seq);
 assert.equal(cache(m,one)[0],(78*one.seq)*576*2);
 assert.equal(inventory[m.id].layers[3].expert[1],m.expert);
}
for(const s of [mega,fsdp,infer])assert.equal(s.cap,64);
const calc=cfg=>estimate('rl',kimi,cfg.rl,cfg);
const actual=initialProfiles(kimi),baseline=calc(actual);
close(baseline.roll.budget.target,64*.7);
assert.equal(baseline.dp,448);
assert.equal(field.dp,112);
assert.equal(baseline.train.localTokens,1024);
const changed=structuredClone(actual);
changed.rl.util=.8;
const more=calc(changed);
close(more.roll.budget.pool-baseline.roll.budget.pool,6.4);
close(more.rows.at(-1).total,baseline.rows.at(-1).total);
changed.rl.cacheBudget=1;
assert.ok(calc(changed).limited);
changed.rl.util=.2;
close(calc(changed).roll.budget.pool,1);
changed.rl.cacheBudget=0;
assert.ok(calc(changed).blocked);
changed.rl.util=.7;
changed.fsdp.cp=4;

assert.equal(calc(changed).train.localTokens,512);
close(calc(changed).stageOff,baseline.stageOff);
changed.fsdp.cp=2;
changed.fsdp.cpu=false;
changed.fsdp.adam=true;
close(calc(changed).stageOff,baseline.train.fullState.adam);
changed.fsdp.adam=false;
changed.rl.paramOff=false;
changed.rl.optimOff=false;
const pre=r=>r.rows.find(row=>row.name==='Prefill').total;
close(pre(calc(changed))-pre(baseline),baseline.train.fullState.weight+baseline.train.fullState.adam);
changed.fsdp.offload=true;
assert.ok(calc(changed).train.total<estimate('fsdp',kimi,{...changed.fsdp,offload:false}).total);
for(const m of models){
 const cfg=compatibleProfiles(actual,kimi,m);
 for(const mode of ['rl','fsdp','mega','infer']){
  const r=estimate(mode,m,cfg[mode],cfg);
  assert.ok(Number.isFinite(r.total),m.name+' '+mode+' '+r.err);
 }
 const rl=estimate('rl',m,cfg.rl,cfg);
 for(const stage of rl.rows)close(stage.total,stage.parts.reduce((v,p)=>v+p.g,0));
}
const auto=estimate('infer',kimi,{...actual.infer,util:.9,budgetMode:'auto'});
close(auto.budget.target,64*.9);
assert.ok(auto.total<auto.cap);
assert.ok(calc({...actual,rl:{...actual.rl,placement:'separate'},infer:{...actual.infer,cap:64}}).roll.budget.target===64*.7);
console.log('Verified GLM headers, CP groups, CPU transfers, pool overrides, separate capacities and defaults across models.');
const busy={...actual.infer,initFree:38,util:.7,budgetMode:'auto'};
assert.ok(estimate('infer',kimi,busy).startupFailed);
assert.ok(estimate('infer',kimi,{...busy,cacheBudget:5}).startupFailed);
assert.ok(!estimate('infer',kimi,{...busy,budgetMode:'demand'}).startupFailed);
for(const m of models){
 const init=initialProfiles(m);
 const r=estimate('rl',m,init.rl,init);
 assert.ok(!r.err);
 const cfg={...mega,pp:4,ep:32,tp:4,etp:2,cp:2,microSteps:3};
 const stages=estimate('mega',m,cfg).pipeline;
 assert.equal(stages[0].inflight,3);assert.equal(stages.at(-1).inflight,1);
 assert.equal(stages.reduce((s,x)=>s+x.depth,0),m.L);
 close(stages.reduce((s,x)=>s+x.routed,0)*cfg.ep*cfg.etp,m.X);
 for(const st of stages){
  close(st.fullState.adam,(st.dense/(cfg.P/cfg.tp/cfg.pp)+st.routed/(cfg.P/cfg.ep/cfg.etp/cfg.pp))*12/Gi);
  assert.ok(st.stage===4?st.logits>0:st.logits===0);
 }
 const cpu=estimate('mega',m,{...cfg,adam:true,offloadPct:50});
 cpu.pipeline.forEach((x,i)=>close(x.parts[2].g,stages[i].parts[2].g/2));
 const rep=estimate('mega',m,{...cfg,distOpt:false});
 rep.pipeline.forEach(x=>close(x.fullState.adam,x.local*12/Gi));
 const hot=estimate('mega',m,{...cfg,routeRows:500000});
 assert.ok(hot.total>rep.parts[0].g&&hot.total>cpu.total);
 const text=stages.map(x=>x.depth).join(',');
 const layout='E'+text.split(',').map(x=>'t*'+x).join('|')+'L';
 close(estimate('mega',m,{...cfg,trainLayout:layout}).total,estimate('mega',m,{...cfg,trainLayout:text}).total);
 assert.ok(estimate('mega',m,{...cfg,trainLayout:'1,1,1,1'}).err);
 assert.ok(estimate('mega',m,{...cfg,etp:7}).err);
}
console.log('Verified full depths, uneven PP, ETP, optimizer groups, routed workspaces and offloading.');
const swapped=estimate('mega',pro,{...mega,swap:true,overlap:true,swapTimes:8});
const splitSwap=estimate('mega',pro,{...mega,swap:true,overlap:true,swapTimes:16});
swapped.pipeline.forEach((p,i)=>{
 close(p.parts[2].g,0);close(p.swap,p.fullState.adam/4);
 close(p.swap,2*splitSwap.pipeline[i].swap);
});


// Physical identities, independent of any run or calibration sample.
assert.deepEqual(Array.from(models,m=>m.repo),['Kimi-K3','DeepSeek-V4-Pro','DeepSeek-V4-Flash','GLM-5.2']);
const base=initialProfiles(kimi);
const actor=r=>r.rows.find(x=>x.name==='Actor 更新');
const total=parts=>parts.reduce((n,x)=>n+x.g,0);
const stage=(s)=>estimate('fsdp',kimi,{...base.fsdp,...s});
close(stage({seq:5120}).logits,3.125);
close(stage({seq:5120,mb:2}).logits,6.25);
close(stage({seq:5120,cp:8}).logits,3.125);
assert.ok(stage({seq:5120,cp:8}).activation<stage({seq:5120}).activation);
assert.ok(stage({reshard:false}).total>stage({reshard:true}).total);
assert.ok(stage({rec:false}).activation>stage({rec:true}).activation);
assert.ok(stage({prefetch:2}).total>=stage({prefetch:1}).total);
const gate=(s)=>stage(s).ops.find(x=>x.name==='SiTU 反向').total;
assert.ok(gate({situ:0})>gate({situ:1024})&&gate({situ:1024})>gate({fused:true}));
const logits=stage({seq:5120}).ops.find(x=>x.name==='词表输出');
close(logits.tensors[0].g,3.125);
for(const model of models){
 const p=initialProfiles(model);
 for(const mode of ['fsdp','mega','infer','rl']){
  const a=estimate(mode,model,p[mode],p);
  const b=estimate(mode,model,{...p[mode],safety:25},p);
  close(a.total,b.total);close(a.theory,b.theory);close(b.recommended,b.total*1.25);
  close(total(a.parts),a.total);
  assert.ok(a.theory>0&&a.total>0&&a.parts.every(x=>x.g>=0&&x.formula));
  if(mode==='rl')continue;
  const env=estimate(mode,model,{...p[mode],allocator:3,os:p[mode].os+1});
  close(env.theory,a.theory);close(env.total,a.total+4);
 }
 for(const backend of ['fsdp','mega'])for(const placement of ['shared','separate']){
  const r={...p.rl,backend,placement,rollIdle:'sleep',ref:'none',buffer:'host',actorExtra:0};
  const a=estimate('rl',model,r,p);
  const tr=estimate(backend,model,{...p[backend],seq:r.prompt+r.out,prompt:r.prompt,out:r.out});
  const row=actor(a);
  const traj=row.parts.find(x=>x.label==='轨迹数据').g;
  close(row.total,tr.total+traj+(placement==='shared'?a.roll.runtime+p.infer.reserve-p[backend].os:0));
  for(const pool of a.poolPlans){
   const rows=a.rows.filter(row=>row.pool===pool.pool);
   close(pool.total,Math.max(...rows.map(x=>x.total)));
   close(pool.theory,Math.max(...rows.map(x=>x.theory)));
  }
  for(const ph of a.roll.stages.flatMap(x=>x.phases))close(ph.total,total(ph.parts));
  const b=estimate('rl',model,{...r,actorExtra:3},p);
  close(actor(b).total,row.total+3);close(actor(b).theory,row.theory);
  assert.equal(a.roll.stages.length,p.infer.pp);
 }
}
for(const cp of [1,2,4,8])for(const boundary of [1024,2048]){
 const p=initialProfiles(kimi);p.fsdp.cp=cp;
 const window=[-1,0,1].map(d=>estimate('rl',kimi,{...p.rl,out:boundary+d},p));
 for(const [a,b] of [[window[0],window[1]],[window[1],window[2]]]){
  close(a.roll.budget.pool,b.roll.budget.pool);
  assert.ok(b.total>=a.total&&b.total-a.total<.1);
  assert.ok(actor(b).total>=actor(a).total&&actor(b).total-actor(a).total<.1);
 }
}
const exact=estimate('infer',kimi,{...base.infer,weight:'w4a8',zeroBytes:1,dequant:true});
assert.ok(exact.stages[0].rows.expand>0);
close(exact.peak.weight-vsWithBase('w4a8').peak.weight,exact.stages[0].rows.reduce((n,x)=>n+x.zero,0));
function vsWithBase(weight){return estimate('infer',kimi,{...base.infer,weight})}
const poolTest=estimate('infer',kimi,{...base.infer,cacheBudget:.001});
assert.ok(poolTest.limited);close(poolTest.theory,vsWithBase('bf').theory);
const bucket=overlap=>estimate('mega',pro,{...mega,gradBucket:512,paramBucket:128,overlap});
close(bucket(true).total-bucket(false).total,.125);
close(bucket(true).theory,bucket(false).theory);
close(estimate('mega',pro,{...mega,swap:true,swapTimes:8,overlap:false}).pipeline[0].swap,swapped.pipeline[0].swap/2);
console.log('Verified theory/runtime separation, logit allocation, phase reuse, CP boundaries, buckets, quantization and safety.');

const pressure=routingStress('rl',kimi,base,calc(base));
assert.equal(pressure.rows,1024*kimi.K);
assert.equal(pressure.bound,1024*base.fsdp.ep);
assert.ok(pressure.stress>pressure.normal);
assert.equal(base.fsdp.routeRows,0);
assert.ok(stage({seq:5120}).ops.some(x=>x.name==='AttnRes'));
const live=calc({...base,rl:{...base.rl,rollIdle:'live'}});
close(actor(live).total-actor(calc(base)).total,live.parked);
const measure=estimate('infer',kimi,{...base.infer,graphs:20,graphMB:32});
close(measure.total-estimate('infer',kimi,base.infer).total,20*32/1024);
const noGraph=estimate('infer',kimi,{...base.infer,graphs:0});
close(estimate('infer',kimi,{...base.infer,graphs:20,graphMB:32,graphGiB:.4}).total-noGraph.total,.4);
for(const cp of [1,2,4,8])for(const M of [1024,2048]){
 const p=initialProfiles(kimi);p.fsdp.cp=cp;
 const seq=[M-1,M,M+1].map(out=>estimate('rl',kimi,{...p.rl,out},p));
 assert.ok(Math.abs(seq[2].total-seq[0].total)<.2);
}

// FSDP2 physical layout and per-window accounting.
const physical=stage({}),flat=stage({dimPad:false});
const root=physical.gatherPlan.root;
assert.ok(root.pad>root.count);
assert.equal(root.pad%base.fsdp.fs,0);
close(root.w,root.pad*physical.prec.compute/Gi);
close(flat.gatherPlan.root.w,root.logical);
close(flat.theory,physical.theory);
assert.ok(physical.actorAllocated>flat.actorAllocated);
assert.ok(physical.gatherPlan.back.get('expert').current>physical.gatherPlan.back.get('shared').current);
assert.ok(physical.phases.some(x=>x.name.includes('规约打包')));
assert.ok(!stage({copyBuffers:false}).phases.some(x=>x.name.includes('规约打包')));
assert.ok(stage({streamOverlap:true}).phases.some(x=>x.parts.some(p=>p.label==='跨流未释放')));
const t0=stage({routeRows:173000,routePad:91});
assert.equal(t0.route.rows,173091);
assert.equal(t0.route.received,173000);
assert.equal(stage({hotTokens:1024}).route.rows,physical.rowBound);
assert.equal(stage({hotTokens:123,routeRows:7900}).route.rows,7900);
assert.equal(stage({hotTokens:100}).route.rows,(1024-100)*kimi.K+100*base.fsdp.ep);
const dx=(s)=>s.route.options.find(x=>x.name==='SiTU 反向').tensors.find(t=>t.label.startsWith('grad_x'));
close(dx(t0).g,t0.route.rows*2*kimi.I*2/Gi);
close(dx(t0).g,dx(stage({routeRows:t0.route.rows,situ:64})).g);
const scoreGate=stage({situ:0}).scoreRoute.options.find(x=>x.name==='SiTU 前向');
assert.ok(scoreGate.tensors.filter(x=>x.bytes===4&&x.shape.endsWith('× '+kimi.I)).length===5);
assert.ok(physical.route.options.some(x=>x.tensors.some(y=>y.label.includes('梯度转置前'))));
const extraWork=stage({moeWorkspace:30});
close(extraWork.actorAllocated,physical.actorAllocated);
close(extraWork.theory,physical.theory);
assert.ok(extraWork.total>physical.total);
close(physical.total-stage({reusedDomains:1}).total,2*base.fsdp.hccl/1024);
for(const s of [physical,flat,t0,extraWork,...swapped.pipeline]){
 close(s.actorAllocated,Math.max(...s.ledger.map(x=>x.allocated)));
 close(s.total,Math.max(...s.ledger.map(x=>x.total)));
 for(const y of s.ledger){
  close(y.allocated,y.static+y.dynamic+y.framework);
  close(y.total,y.allocated+y.device);
 }
}
for(const placement of ['shared','separate']){
 const r={...base.rl,placement,rollIdle:'sleep'};
 const test=extra=>estimate('rl',kimi,{...r,sleepExtra:extra},base);
 const diff=name=>test(1).rows.find(x=>x.name===name).total-test(0).rows.find(x=>x.name===name).total;
 close(diff('Actor 更新'),+(placement==='shared'));close(diff('旧策略打分'),+(placement==='shared'));
 close(diff('Decode'),0);close(test(0).actorRaw,test(1).actorRaw);
}
console.log('Verified module padding, packed buffers, routed tensor shapes, lifecycle tiers and sleep isolation.');
