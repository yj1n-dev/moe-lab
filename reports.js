function reportTables(r){
 const tables=[];
 if(r.pipeline)tables.push(['训练流水段',[['PP','首层','末层','单卡可训练参数','路由表元素','权重 GiB','梯度 GiB','优化器 GiB','词表 GiB','MoE 反向 GiB','激活 GiB','更新换入 GiB','单卡估算 GiB'],...r.pipeline.map(x=>[x.stage,x.first+1,x.end,x.local,x.table,...x.parts.slice(0,3).map(p=>p.g),x.logits,x.moe,x.activation,x.swap,x.total])]]);
 if(r.sharding?.length)tables.push(['FSDP 分片',[['参数组','切分数','副本数','权重 GiB','梯度 GiB','Adam GiB'],...r.sharding]]);
 if(r.rows){
  tables.push(['卸载影响',[['每卡 GiB','未卸载','更新驻留','采样期共卡驻留'],...r.impact]]);
  tables.push(['强化学习阶段',[['阶段','卡池','训练 PP','单卡 GiB','上限 GiB','余量 GiB','占比 %'],...r.rows.map(p=>[p.name,p.pool,p.trainStage??'',p.total,p.cap,p.free,p.pct])]]);
  tables.push(['阶段明细',[['阶段','卡池','显存项','GiB','公式'],...r.rows.flatMap(p=>p.parts.map(x=>[p.name,p.pool,x.label,x.g,x.formula]))]]);
  tables.push(['资源布局',[['项目','数值'],['训练卡数',r.trainingCards],['推理卡数',r.rolloutCards],['总卡数',r.totalCards],['采样实例数',r.copies],['轨迹数',r.samples],['采样轮数',r.waves]]]);
  tables.push(...reportTables(r.train),...reportTables(r.roll));
 }
 if(r.stages){
  tables.push(['缓存预算',[['PP','比例','初始化预算','非 KV','缓存池','需求','不足','模式'],...r.budgets.map((b,i)=>[i+1,b.automatic?b.ratio:null,b.automatic?b.target:null,b.nonKV,b.pool,b.need,b.deficit,b.automatic?'自动':b.manual?'固定':'按需'])]]);
  tables.push(['推理各段峰值',[['流水段','起始层','结束层','阶段','权重 GiB','KV 需求','状态或索引需求','实际池 GiB','工作区 GiB','运行时 GiB','预留 GiB','合计 GiB'],...r.stages.flatMap(s=>s.phases.map(p=>[p.stage,p.start+1,p.end,p.name,p.weight,p.kv,p.state,p.cacheG,p.work,p.runtime,p.total-p.weight-p.cacheG-p.work-p.runtime,p.total]))]]);
  tables.push(['推理分段权重',[['流水段','模块','张量数','切分数','原始 GiB','单卡 GiB','其中尺度 GiB','其中零点 GiB'],...r.stages.flatMap((s,i)=>s.rows.map(x=>[i+1,x.name,x.tensors,x.shard,x.raw,x.g,x.scale,x.zero]))]]);
 }
 return tables;
}
function dataTable(head,rows){
 return '<div class="scroll"><table class="detailsTable"><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function reportPanels(r,m){
 const panel=(title,body,ico='layers')=>'<section class="panel extra"><h2>'+icon(ico,20)+title+'</h2>'+body+'</section>';
 const pipe=r.train?.pipeline||r.pipeline;
 const training=pipe?panel('Megatron · 训练流水段',dataTable(['PP','层号','本地参数 (B)','权重','梯度','Adam','合计 GiB'],pipe.map(x=>[x.stage,x.first+1+'–'+x.end,((x.local+x.table)/1e9).toFixed(4),...x.parts.slice(0,3).map(v=>fmt(v.g)),'<b>'+fmt(x.total)+'</b>']))+'<p class="small">本地参数按单个 rank 的元素数统计，包含哈希路由表。合计另含算子、激活、通信和运行时，不含共卡的其他角色。最重段为 PP '+(r.train||r).stage+'。</p>','split'):'';
 if(r.rows){
  const metrics=r.pools.map(p=>'<div><span>'+p.pool+' · '+(p.pool==='推理池'?r.rolloutCards:r.trainingCards)+' 卡</span><b>'+fmt(p.total)+' / '+p.cap+' GiB</b><span>'+p.name+' · '+(p.free<0?'超出 ':'剩余 ')+fmt(Math.abs(p.free))+' GiB</span></div>').join('');
  const details=r.rows.map(p=>'<details class="phase"><summary><span>'+p.name+'<small>'+p.pool+(p.trainStage?' · PP '+p.trainStage:'')+'</small></span><span class="meter"><i style="width:'+Math.min(100,p.pct)+'%;background:'+(p.free<0?'#e46c82':'var(--accent)')+'"></i></span><b>'+fmt(p.total)+'</b><span class="'+(p.free<0?'red':'')+'">'+p.pct.toFixed(1)+'%</span>'+icon('down',15)+'</summary><div>'+p.parts.map(x=>'<p><b>'+x.label+' · '+fmt(x.g)+' GiB</b> '+x.formula+'</p>').join('')+'</div></details>').join('');
  const offload=panel('卸载前后 · 每张训练卡'+(r.impactStage?' · PP '+r.impactStage:''),dataTable(['分片','未卸载','更新驻留','采样共卡驻留'],r.impact.map(([k,...v])=>[k,...v.map(x=>x===null?'异卡':fmt(x))]))+
   '<p class="note">CPU 承接更新期分片约 '+fmt(r.stageOff)+' GiB / 卡。'+(r.shared?'采样时额外卸载权重与 Adam 共 '+fmt(r.sampleOff)+' GiB。训练期推理权重和缓存保留 '+fmt(r.parked)+' GiB。':'采样在独立卡池。')+'工作区、通信、图与系统开销另计，分片差额不等于峰值降幅。</p>','tune');
  return panel((r.shared?'训推共卡':'训推异卡')+' · '+r.totalCards+' 张卡','<div class="metrics poolmetrics">'+metrics+'</div><p class="note">CP '+r.cp+' · '+r.dp+' 个训练数据组 · 每卡 '+r.train.localTokens+' 个局部 token / 计算批次<br>'+r.copies+' 个推理实例 × '+r.unit+' 卡 · 每实例最多 '+r.concurrent+' 条并发<br>'+r.samples+' 条轨迹 · 约 '+r.waves+' 轮采样 · 共'+(r.shared?'用一个卡池':'两个独立卡池')+'</p>','split')+panel('分阶段显存','<p class="small">按所在卡池的单卡上限计算占比，展开查看驻留明细。单位为 GiB。</p>'+details,'compare')+training+offload;
 }
 if(training)return training;
 if(r.stages){
  const inventoryInfo=inventory[m.id];
  const byStage=r.stages.map((x,i)=>[(i+1)+' · 层 '+(x.start+1)+'–'+x.end,fmt(x.weight),fmt(x.phases[0].total),fmt(x.phases[1].total),'<b>'+fmt(x.peak)+'</b>']);
  const stageDetails=r.stages.map((x,i)=>'<details class="weightDetail" '+(i===r.peak.stage-1?'open':'')+'><summary>PP '+(i+1)+' · 层 '+(x.start+1)+'–'+x.end+' · '+fmt(x.weight)+' GiB / 卡</summary>'+dataTable(['模块','原始','切分数','单卡','其中尺度','其中零点'],x.rows.map(v=>[v.name,fmt(v.raw),v.shard,fmt(v.g),v.scale?v.scale.toFixed(4):'—',v.zero?v.zero.toFixed(4):'—']))+'</details>').join('');
  const url='https://modelscope.cn/models/'+(m.id===3?'ZhipuAI/':m.id?'deepseek-ai/':'moonshotai/')+m.repo;
  return panel('流水段与阶段峰值',dataTable(['段 · 层号','权重','Prefill','Decode','峰值'],byStage)+'<p class="small">单位为 GiB。Prefill 与 Decode 分别包含该阶段的权重、缓存、激活、通信和运行时。</p>','compare')+
  panel('权重切分明细','<p class="small">'+link(url,'ModelScope')+' · '+inventoryInfo.shards+' 个分片 · '+inventoryInfo.count.toLocaleString()+' 个张量 · 完整文件内张量合计 '+fmt(inventoryInfo.bytes/Gi)+' GiB</p>'+stageDetails+'<p class="small">单位为 GiB，尺度已含在单卡值内。原始列为该段的原始存储量，仅展示参与本次部署的模块。</p>');
 }
 if(r.sharding?.length)return panel('FSDP 分片明细',dataTable(['参数组','切分数','副本数','权重','梯度','Adam'],r.sharding.map(x=>x.map((v,i)=>i>=3?fmt(v):v)))+'<p class="small">单位为 GiB。单次聚合单元 '+fmt(r.gather)+' GiB。副本之间各保存一套分片。</p>','split');
 return '';
}
function budgetPanel(result){
 const r=result.roll||result;
 if(!r.budget)return '';
 const rl=!!result.roll,shared=result.shared;
 const b=r.budget,manual=b.manual,auto=b.automatic;
 const metrics=rows=>'<div class="metrics">'+rows.map(([k,v])=>'<div><span>'+k+'</span><b>'+v+'</b></div>').join('')+'</div>';
 const title=rl?'Rollout 预算':'纯推理预算';
 const limit=Math.max(...r.budgets.map(x=>x.deficit));
 const needRatio=Math.max(...r.budgets.map(x=>(x.need+x.nonKV)/r.cap));
 const stage=r.budgets.indexOf(b)+1;
 const active=rl?Math.max(...result.rows.filter(x=>['Prefill','Decode'].includes(x.name)).map(x=>x.total)):r.total;
 const guard=r.cap-active;
 const maxRatio=b.ratio+guard/r.cap;
 const top=auto?[['初始化预算',fmt(b.target)],['非 KV',fmt(b.nonKV)],['可分配缓存',fmt(b.pool)],['目标需求',fmt(b.need)]]:[['单卡容量',fmt(r.cap)],['目标需求',fmt(b.need)],['缓存池',manual?fmt(b.pool):'按需'],['阶段余量',fmt(guard)]];
 const text=auto?'可见容量 '+r.cap+' × '+b.ratio+' = '+fmt(b.target)+' GiB。减去'+(rl&&states.rl.profile?'指定的非 KV 总量':'权重与预估 profiling 开销')+'后给 KV 和状态池。':manual?'固定缓存池已覆盖 gpu_memory_utilization，比例仍可能影响部分 vLLM-Ascend 版本的启动空闲检查。':'按需模式仅计逻辑缓存。切换 vLLM 自动分池可估算启动时预分配的内存。';
 const warn=r.startupFailed?'启动空闲 '+fmt(r.initFree)+' GiB 低于所请求的 '+fmt(b.target)+' GiB，部分 vLLM-Ascend 版本可能在分池前拒绝启动。':r.blocked?'非 KV 已达到初始化预算，无法创建缓存池。':r.limited?'缓存最多缺 '+fmt(limit)+' GiB，可能抢占或降低并发，不能按当前目标并发规划。':'';
 const explain=shared?'共卡还需容纳 Actor、辅助模型、通信、图捕获与同步临时区。Level 1 休眠将受管权重备份到 CPU，释放权重映射并丢弃 KV，运行时和其他进程仍可能驻留。若已休眠，调低比例通常无法消除 Actor 反向 OOM。':rl?'异卡只在推理池分配缓存。训练状态留在训练池，同步接收仍要给临时缓冲留空间。':'纯推理通常没有共卡 Actor、参考模型和权重交接，仍需为图捕获、运行时和分配器留空间。';
 const ratio=auto?'按目标并发至少需要 '+(needRatio*100).toFixed(1)+'% 的初始化预算。'+(!r.blocked&&r.cap===result.cap&&maxRatio<1?'按当前采样工作区推算，'+(maxRatio<needRatio?'容量与并发要求冲突。':'占满整卡的理论边界约为 '+(maxRatio*100).toFixed(1)+'%，实际需再留余量。'):''):'';
 return '<section class="panel extra budget"><div class="row"><h2>'+icon('infer')+title+'</h2><span class="tag alt">PP '+stage+' · GiB</span></div>'+metrics(top)+
 '<p class="small">'+text+' '+ratio+'</p>'+(warn?'<p class="warning">'+warn+'</p>':'')+
 '<p class="note"><b>'+(rl?'采样':'推理')+'阶段'+(guard<0?'超出 ':'余量 ')+fmt(Math.abs(guard))+' GiB</b> · gpu_memory_utilization 用于启动分池，运行时整卡仍可能超过此比例。'+explain+'</p>'+
 '</section>';
}
function precisionRows(model,kind,state){
 if(kind==='infer'){
  return [['方案','权重','Prefill','Decode','峰值','缓存池','调度'],...Object.entries(inferModes).map(([weight,name])=>{
   const r=inference(model,{...state.infer,weight});
   const max=k=>Math.max(...r.stages.map(x=>x.phases[k].total));
   return [name,Math.max(...r.stages.map(x=>x.weight)),max(0),max(1),r.total,r.budget.pool??'按需',r.blocked?'启动不足':r.limited?'缓存不足':'—'];
  })];
 }
 if(kind==='rl'){
  const k=state.rl.backend;
  const pairs=[[state[k].precision,state.infer.weight],['native','native'],['bf','bf'],['bf','native'],['bf','w8a8'],['bf','w4a8'],['fp8','fp8'],['fp32','bf']];
  return [['Actor','Rollout','Actor 更新','采样峰值','瓶颈卡池','占比 %','缓存池','调度'],...pairs.filter(([a,b],i)=>pairs.findIndex(([x,y])=>x===a&&y===b)===i).map(([a,b])=>{
   const profiles={...state,[k]:{...state[k],precision:a},infer:{...state.infer,weight:b}};
   const r=reinforcement(model,{...state.rl,profile:b===state.infer.weight?state.rl.profile:0,actorExtra:a===state[k].precision?state.rl.actorExtra:0},profiles);
   return [trainModes[a],inferModes[b],r.rows.at(-1).total,Math.max(...r.rows.filter(x=>['Prefill','Decode'].includes(x.name)).map(x=>x.total)),r.pools.reduce((a,b)=>a.pct>b.pct?a:b).pool,r.pct,r.roll.budget.pool,r.blocked?'启动不足':r.limited?'缓存不足':'—'];
  })];
 }
 return [['方案','权重','梯度','优化器','峰值'],...Object.entries(trainModes).map(([precision,name])=>{
  const r=estimate(kind,model,{...state[kind],precision});
  return [name,...r.parts.slice(0,3).map(x=>x.g),r.total];
 })];
}
function precisionPanel(m){
 const [head,...rows]=precisionRows(m,mode,states);
 const selected=mode==='infer'?inferModes[states.infer.weight]:mode==='rl'?null:trainModes[states[mode].precision];
 const table=dataTable(head,rows.map((row,i)=>row.map((v,j)=>typeof v==='number'?fmt(v):j===0&&(v===selected||mode==='rl'&&!i)?'<strong style="color:var(--accent)">'+v+'</strong>':v)));
 return '<section class="panel extra"><details class="comparePrecision"><summary>同配置精度对比</summary><p class="small">紫色为当前组合。仅改变权重与计算方案，保持并行、缓存、梯度、优化器及卸载设置。单位为 GiB，方案不代表硬件支持。自动分池时，权重缩小可转化为更多缓存，整卡峰值可能接近。</p>'+table+'</details></section>';
}
function ledgerTables(r){
 const train=r.train||(r.phases?r:null),roll=r.roll||(r.stages?r:null);
 const t=[['资源池','理论 GiB','运行峰值 GiB','安全余量 %','建议 GiB','单卡容量 GiB'],
  ...(r.poolPlans||[{...r,pool:'单卡'}]).map(p=>[p.pool,p.theory,p.total,r.safety,p.recommended,p.cap])];
 const out=[['容量规划',t],['峰值分解',[['类别','同时驻留项','GiB'],...r.parts.map(x=>[x.tier||(x.env?'运行开销':'张量'),x.label,x.g])]]];
 if(r.stress){
  const a=r.stress;
  out.push(['极端路由压力',[['阶段','当前行数','集中行数上界','当前 GiB','压力 GiB','容量 GiB'],[r.rows?'Actor 更新':'训练',a.rows,a.bound,a.normal,a.stress,a.cap],...(r.rows?[['旧策略打分',a.rows,a.bound,a.score,a.scoreStress,a.cap]]:[])]]);
 }
 if(r.rows){
  const update=r.rows.find(x=>x.name==='Actor 更新');
  const sameStage=train.pipeline?train.pipeline[update.trainStage-1]:train;
  out.push(['Actor 更新核对',[['同一训练段','GiB'],['独立训练峰值',sameStage.total],...update.parts.slice(sameStage.parts.length).map(x=>[x.label,x.g]),['Actor 更新合计',update.total]]]);
 }
 if(r.rows)out.push(['调度阶段',[['阶段','理论 GiB','运行峰值 GiB','卡池'],...r.rows.map(x=>[x.name,x.theory,x.total,x.pool])]]);
 if(train){
  const stages=train.pipeline||[train];
  const phases=stages.flatMap(x=>x.ledger.map(y=>[x.stage||1,y.name,y.static,y.dynamic,y.framework,y.device,y.allocated,y.total])).sort((a,b)=>b[7]-a[7]);
  const header=['PP','执行窗口','1A 常驻 GiB','1B 计算 GiB','2A 框架 GiB','2B 运行时 GiB','分配估算 GiB','合计 GiB'];
  out.push(['训练分层峰值',[header,...stages.map(s=>phases.find(y=>y[0]===(s.stage||1)))]]);
  out.push(['训练生命周期',[header,...phases]]);
  out.push(['MoE 路由与张量',[['PP','均衡行数','无填充上界','实际或推导','含填充','阶段','最大单项','形状','元素 B','单项 GiB','同时驻留 GiB'],
    ...stages.flatMap(x=>[x.scoreRoute,x.route].flatMap((a,i)=>a?a.options.map(o=>{
     const v=o.tensors.reduce((u,v)=>u.g>=v.g?u:v);
     return [x.stage||1,a.even,a.bound,a.received,a.rows,(i?'反向':'打分')+' · '+o.name,v.label,v.shape,v.bytes,v.g,o.total];
    }):[]))]]);
  if(train.gatherPlan){
   const g=train.gatherPlan;
   const units=[g.root,...g.summary];
   const rows=units.map(v=>[Array.isArray(v.type)?v.type.join(' / '):v.type,v.shards,v.count,v.pad,v.logical,v.w-v.logical,v.parent||0,v.ahead||0,v.rs]);
   out.push(['FSDP 聚合窗口',[['单元','切分数','逻辑元素','对齐元素','聚合 GiB','补齐 GiB','父模块 GiB','前向预取 GiB','规约输入 GiB'],...Array.from(new Map(rows.map(row=>[row.join('|'),row])).values())]]);
  }
  out.push(['打分生命周期',[['PP','执行窗口','动态理论 GiB','动态运行 GiB'],...stages.flatMap(x=>x.scoring.map(y=>[x.stage||1,y.name,y.theory,y.total]))]]);
  out.push(['训练分项公式',[['PP','阶段','项目','GiB','公式'],...stages.flatMap(x=>[
   ...[...x.state,...x.rt].map(a=>[x.stage||1,'常驻',a.label,a.g,a.formula]),
   ...x.phases.flatMap(y=>y.parts.map(a=>[x.stage||1,y.name,a.label,a.g,a.formula]))
  ])]]);
  out.push(['训练张量',tensorRows(stages.flatMap(x=>x.ops.map(op=>['PP '+(x.stage||1),op])))]);
  out.push(['优化器驻留',[['PP','一阶矩 GiB','二阶矩 GiB','主权重 GiB','共计 GiB'],...stages.map(x=>[x.stage||1,x.state[2].g*x.prec.moments/2/x.prec.opt,x.state[2].g*x.prec.moments/2/x.prec.opt,x.state[2].g*x.prec.master/x.prec.opt,x.state[2].g])]]);
 }
 if(roll)out.push(['推理分项公式',[['PP','阶段','项目','GiB','公式'],...roll.stages.flatMap((s,i)=>s.phases.flatMap(p=>p.parts.map(a=>[i+1,p.name,a.label,a.g,a.formula]))) ]]);
 if(roll)out.push(['推理张量',tensorRows(roll.stages.flatMap((x,i)=>x.phases.flatMap(p=>p.ops.ops.map(op=>['PP '+(i+1)+' '+p.name,op]))))]);
 return out;
}
function tensorRows(groups){
 return [['范围','算子','张量','形状','元素 B','GiB'],...groups.flatMap(([label,op])=>op.tensors.map(x=>[label,op.name,x.label,x.shape,x.bytes,x.g]))];
}
function explainPlan(r){
 const roll=r.roll||r;
 const views=ledgerTables(r);
 const warning=roll.blocked||roll.limited;
 const table=([title,[head,...rows]])=>'<details class="ledgerTable'+(head.includes('公式')?' equationTable':'')+'" '+(title==='容量规划'&&r.poolPlans?.length===2?'open':'')+'><summary>'+title+'</summary>'+dataTable(head,rows.map(row=>row.map((x,i)=>typeof x==='number'&&head[i].includes('GiB')?x.toFixed(4):x)))+'</details>';
 const env=totalOf(r.parts.filter(x=>x.env));
 return '<section class="panel ledger"><h2>'+icon('layers',19)+'显存计算明细</h2>'+
 '<p class="small">运行峰值由同一时刻的 '+fmt(r.total-env)+' GiB 张量与 '+fmt(env)+' GiB 运行开销组成。理论峰值按目标需求独立取最大值，两者可能出现在不同阶段。建议容量按当前分池与安全余量计算。</p>'+
 (r.stress?'<p class="note">路由压力检查 · 当前每卡 '+r.stress.rows.toLocaleString()+' 行。若每个 token 都选中尽可能多的本地专家，'+(r.rows?'Actor 更新':'训练')+'可达 '+fmt(r.stress.stress)+' GiB'+(r.rows?'，旧策略打分可达 '+fmt(r.stress.scoreStress)+' GiB':'')+'。此项是无填充的极端情形，不计入建议容量。可按 AllToAll 接收结果调整实际接收行数。</p>':'')+
 (warning?'<p class="note bad">当前分池或启动条件未满足。建议容量只覆盖当前分配，不能保证目标并发可运行。</p>':'')+
 '<p class="small">'+(r.train||r.ledger?'训练分配估算包含静态状态、动态计算与框架张量，排除系统、通信域、通用预留和独立工作区。PP 从 1 开始编号。':'')+'下表按算子列出候选张量。不同子阶段分时执行，不能将各行直接累加。</p>'+views.map(table).join('')+'</section>';
}
