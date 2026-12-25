const $=id=>document.getElementById(id);
const paths={
 train:'M4 4h16v16H4z M8 8h8v8H8z M9 1v3m6 0V1M9 20v3m6 0v-3M1 9h3m0 6H1M20 9h3m0 6h-3',
 infer:'M13 2 3 14h8l-1 8 11-13h-9z',compare:'M4 20V10h4v10zM10 20V4h4v16zM16 20V8h4v12z',
 docs:'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M9.5 9a2.5 2.5 0 1 1 4.2 2c-1.3 1-1.7 1.3-1.7 2.5M12 17h.01',
 moon:'M20.5 14A9 9 0 0 1 10 3a9 9 0 1 0 10.5 11Z',sun:'M12 7a5 5 0 1 0 .1 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1 1m14 14 1 1M4 20l1-1M19 5l1-1',
 reset:'M3 11a9 9 0 1 1 2 7M3 4v7h7',save:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 model:'m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10',split:'M9 2h6v5H9zM2 17h7v5H2zM15 17h7v5h-7zM12 7v5M5.5 17v-5h13v5',
 batch:'M3 5h18v5H3zM3 14h18v5H3zM7 7.5h.1M7 16.5h.1',
 tune:'M3 6h4m4 0h10M3 17h10m4 0h4M7 3v6h4V3zM13 14v6h4v-6z',
 pie:'M10 3a9 9 0 1 0 11 11H10zM14 2v8h8a9 9 0 0 0-8-8z',
 down:'m6 9 6 6 6-6',ok:'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M8 12l3 3 5-6',warn:'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M12 7v6m0 3h.01',
 layers:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5'
};
function icon(key,w=18){return '<svg width="'+w+'" height="'+w+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[key]+'"/></svg>'}
const palette=['#7057ed','#4198fa','#20bea6','#ffb448','#ed779c','#97a2bc','#a27cfc','#dd7651','#47baca','#846b42'];
const fmt=x=>x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const size=m=>m.size>=1000?m.size/1000+'T':m.size+'B';
const eco='https://eco-sphere.github.io/infer-memory-visualizer/';
const link=(href,title,cls='')=>'<a class="'+cls+'" href="'+href+'" target="_blank" rel="noopener">'+title+'</a>';
const labels={mega:'Megatron',fsdp:'FSDP',rl:'强化学习',infer:'精细估算',eco:'Eco-Sphere 原版',compare:'模型对比'};
let compareMode='rl',mode='rl',lastTrain='fsdp',lastInfer='infer',mid=0,states=initialProfiles(models[0]),report,compareRows=[];
let dark=false,editingRL=false;
try{dark=localStorage.getItem('moe-theme')==='dark'}catch{}
function applyTheme(){document.documentElement.classList.toggle('dark',dark);$('theme').innerHTML=icon(dark?'sun':'moon',20)}
$('theme').onclick=()=>{dark=!dark;applyTheme();try{localStorage.setItem('moe-theme',dark?'dark':'light')}catch{}};
applyTheme();
$('docs').innerHTML=icon('docs')+'计算说明';
$('docs').onclick=()=>$('help').showModal();
$('sources').innerHTML=models.map(m=>link(m.url,m.name)).join(' · ');
const dot=i=>'<i class="dot" style="background:'+palette[i%palette.length]+'"></i>';
// WebKit native select popups still reference the select and its option nodes
// during input/change callbacks and dismissal. Never remove or move a select
// synchronously from those handlers: coalesce and defer form refreshes to a
// macrotask after the native callback has unwound, and keep the model selector
// section (including #pick and its options) permanently mounted across switches.
let viewTimer=null,viewSeq=0;
function scheduleView(opts={}){
 clearTimeout(viewTimer);
 const seq=++viewSeq;
 viewTimer=setTimeout(()=>{
  viewTimer=null;
  if(seq!==viewSeq)return;
  view(opts);
 },0);
}
// Rebuild siblings around a preserved select without ever detaching the select
// itself. Only runs from deferred view() tasks, never inside native popups.
function renderFormFields(formMarkup,preserveSelectId){
 const container=$('form-fields');
 if(!preserveSelectId||preserveSelectId==='pick'||!container){
  if(container)container.innerHTML=formMarkup;
  return;
 }
 const active=document.getElementById(preserveSelectId);
 const template=document.createElement('template');
 template.innerHTML=formMarkup;
 const next0=template.content.getElementById(preserveSelectId);
 if(!active||!container.contains(active)||!next0){container.innerHTML=formMarkup;return}
 const curChain=[],nextChain=[];
 for(let n=active;n&&n!==container;n=n.parentNode)curChain.push(n);
 for(let n=next0;n&&n!==template.content;n=n.parentNode)nextChain.push(n);
 if(curChain.length!==nextChain.length||curChain.some((n,i)=>n.tagName!==nextChain[i].tagName)){
  container.innerHTML=formMarkup;
  return;
 }
 let current=active,next=next0;
 while(current!==container){
  while(current.previousSibling)current.previousSibling.remove();
  while(current.nextSibling)current.nextSibling.remove();
  while(next.previousSibling)current.parentNode.insertBefore(next.previousSibling,current.parentNode.firstChild);
  while(next.nextSibling)current.parentNode.appendChild(next.nextSibling);
  if(current!==active)current.className=next.className;
  current=current.parentNode;
  next=next.parentNode;
 }
}
function view(opts={}){
 clearTimeout(viewTimer);viewTimer=null;viewSeq++;
 hideTip();
 const m=models[mid],s=states[mode],inf=['eco','infer'].includes(mode),cmp=mode==='compare';
 const tab=(id,title)=>'<button data-page="'+id+'" class="'+(mode===id?'on':'')+'" aria-pressed="'+(mode===id)+'">'+title+'</button>';
 $('nav').innerHTML=tab(lastTrain,icon('train')+'训练显存')+tab(lastInfer,icon('infer')+'推理显存')+tab('rl',icon('layers')+'强化学习')+tab('compare',icon('compare')+'模型对比');
 $('heading').innerHTML='<h1>'+(cmp?'模型对比':mode==='rl'?'强化学习显存分析':inf?'推理显存分析':'训练显存分析')+'</h1>'+(cmp||mode==='rl'?'':'<div class="seg">'+(inf?['infer','eco']:['mega','fsdp']).map(k=>tab(k,labels[k])).join('')+'</div>');
 $('actions').innerHTML=mode==='eco'?link(eco,'新窗口打开','btn'):(cmp?'':'<button id="reset">'+icon('reset',16)+'重置参数</button>')+'<button class="primary" id="export">'+icon('save',16)+'导出 Excel</button>';
 if(editingRL&&mode!=='rl')$('actions').insertAdjacentHTML('afterbegin','<button class="returnRL" data-page="rl">'+icon('layers',16)+'返回强化学习</button>');
 if(mode==='eco'){
  $('workspace').innerHTML='<p class="small" style="margin-bottom:13px">在下方选择厂商和权重，联网加载张量。Kimi K3 的 MLA 缓存与 KDA 状态可在「精细估算」中查看。此处为第三方独立页面，参数说明由原站提供。</p><iframe title="Eco-Sphere Infer Memory Visualizer" src="'+eco+'"></iframe>';
  return;
 }
 $('export').onclick=exportData;
 if(cmp){compare();return}
 $('reset').onclick=()=>{
  const init=initialProfiles(m);
  if(mode==='rl'){states=init;lastTrain=states.rl.backend}
  else{states[mode]=init[mode];if(mode==='infer')clearProfile()}
  view();
 };
 const rl=mode==='rl',mega=mode==='mega';
 const quant=["w4a8","int4","w8a16","w8a8","fp8"].includes(s.weight);
 function field(k,t,control,wide=false,tip){
  return '<div class="field '+(wide?'wide':'')+'"><div class="fieldtitle"><label for="param-'+k+'">'+t+'</label>'+question(k,t,tip)+'</div>'+control+'</div>';
 }
 function num(k,t,min=1,max=1048576,step=1,tip){return field(k,t,'<input type="number" required id="param-'+k+'" name="'+k+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+s[k]+'">',false,tip)}
 function sel(k,t,options,wide=false){return field(k,t,'<select id="param-'+k+'" name="'+k+'">'+Object.entries(options).map(([v,n])=>'<option value="'+v+'" '+(s[k]==v?'selected':'')+'>'+n+'</option>').join('')+'</select>',wide)}
 function linked(scope,k,t,options){
  const cfg=states[scope];
  return field(k,t,'<select id="param-'+k+'" name="'+k+'" data-scope="'+scope+'">'+Object.entries(options).map(([v,n])=>'<option value="'+v+'" '+(String(cfg[k])===v?'selected':'')+'>'+n+'</option>').join('')+'</select>',true);
 }
 function remote(scope,k,t,min=1,step=1){
  return field(k,t,'<input required id="param-'+k+'" name="'+k+'" data-scope="'+scope+'" type="number" min="'+min+'" max="'+(k==='offloadPct'?100:['routeRows','routePad'].includes(k)?2147483647:1048576)+'" step="'+step+'" value="'+states[scope][k]+'">');
 }
 function toggle(scope,k,t){
  return '<div class="toggle wide"><div class="fieldtitle"><label for="param-'+k+'">'+t+'</label>'+question(k,t)+'</div><input id="param-'+k+'" type="checkbox" name="'+k+'" data-scope="'+scope+'" '+(states[scope][k]?'checked':'')+'></div>';
 }
 function layoutInput(scope){
  const v=states[scope].trainLayout.replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;');
  return field('trainLayout','训练流水段层数','<input name="trainLayout" id="param-trainLayout" type="text" data-scope="mega" placeholder="共 '+m.L+' 层，留空自动分配" value="'+v+'">',true);
 }
 function check(k,t){return '<div class="toggle wide"><div class="fieldtitle"><label for="param-'+k+'">'+t+'</label>'+question(k,t)+'</div><input id="param-'+k+'" type="checkbox" name="'+k+'" '+(s[k]?'checked':'')+'></div>'}
 function section(i,title,body){return '<section><h2 class="section">'+icon(i,18)+title+'</h2><div class="grid">'+body+'</div></section>'}
 const modelMeta='<span class="tag">MoE · '+size(m)+'</span><span class="tag alt">'+m.L+' 层</span><span class="tag alt">Top-'+m.K+' / '+m.E+' 专家</span>';
 const modelBadge=mid?icon('model',22):'<b>K</b>';
 const model='<section id="model-section"><h2 class="section">'+icon('model',18)+'模型选择'+question('pick','模型选择')+'</h2><div class="grid"><div class="wide"><div class="model"><span id="model-badge">'+modelBadge+'</span><select id="pick" aria-label="选择模型">'+models.map(x=>'<option value="'+x.id+'" '+(x.id===mid?'selected':'')+'>'+x.name+'</option>').join('')+'</select></div><div class="modelinfo">'+modelMeta+'</div></div></div></section>';
 let form= '';
 if(rl){
  const shared=s.placement==='shared',ppo=s.algorithm==='PPO';
  const t=states[s.backend],u=states.infer;
  form=section('split','训练与采样',sel('backend','训练后端',{mega:'Megatron',fsdp:'FSDP'})+sel('algorithm','算法',{GRPO:'GRPO',PPO:'PPO'})+sel('placement','卡池布局',{shared:'训推共卡',separate:'训推异卡'},shared)+(shared?'':num('copies','推理实例数'))+
   remote(s.backend,'cap',shared?'单卡容量 (GiB)':'训练卡 (GiB)',1,.01)+remote(s.backend,'cp','上下文并行 CP')+
   remote(s.backend,'P','训练总卡数')+remote(s.backend,'ep','专家并行 EP')+
   (s.backend==='fsdp'?remote('fsdp','fs','稠密 FSDP',0)+remote('fsdp','efsdp','专家 EFSDP',0):remote('mega','tp','张量并行 TP')+remote('mega','pp','流水并行 PP')+remote('mega','etp','专家张量 ETP')+remote('mega','microSteps','流水线微批数')+layoutInput('mega')+linked('mega','grad','梯度与规约',{2:'BF16 / FP16',4:'FP32'})+toggle('mega','sp','序列并行 SP')+toggle('mega','distOpt','分布式优化器'))+
   linked(s.backend,'precision','Actor 训练精度',trainModes)+linked('infer','weight','Rollout 推理精度',inferModes)+
   '<div class="wide small">修改同步到训练、推理页。长度以本页为准。</div><button data-edit="'+s.backend+'">配置训练 · '+t.P+' 卡</button><button data-edit="infer">配置推理 · '+u.dp*u.pp*u.tp+' 卡</button>')+
   section('layers','MoE 路由与填充',remote(s.backend,'routeRows','实际接收行数',0)+remote(s.backend,'routePad','额外填充行数',0)+remote(s.backend,'hotTokens','集中 token 数',0)+'<span class="small">接收行数为 0 时，按集中 token 和其余均衡路由估算</span>')+
   section('tune','Rollout 缓存预算',num('util','利用率比例',.001,1,.001)+num('cacheBudget','固定池 (GiB)',0,65536,.001)+'<span class="small wide">gpu_memory_utilization · 固定池填 0 自动分配，正值覆盖比例。</span>'+num('profile','非 KV (GiB)',0,65536,.001)+remote('infer','bs','实例总并发')+remote('infer','initFree','启动空闲 GiB',0,.01)+remote('infer','graphGiB','图占用 GiB',0,.001)+'<span class="small wide">非 KV 和图占用填 0 自动估算，启动空闲填 0 跳过启动检查。'+(shared?'共卡跟随训练容量。':'推理池单卡 '+u.cap+' GiB，在配置推理中修改。')+'</span>')+
   section('tune','卸载与休眠',(s.backend==='fsdp'?toggle('fsdp','cpu','FSDP2 整体 CPU 卸载')+toggle('fsdp','offload','激活卸载到 CPU'):'')+
   (t.cpu?'<span class="small wide">offload_policy 已接管参数、梯度和优化器分片。独立卸载开关不再重复生效。</span>':(s.backend==='mega'?toggle('mega','swap','MindSpeed 优化器换入换出'):'')+(t.swap?remote('mega','swapTimes','换入批次数'):toggle(s.backend,'adam','Adam 卸载到 CPU'))+(s.backend==='mega'&&!t.swap&&t.adam?remote('mega','offloadPct','卸载比例 (%)',0):'')+check('paramOff','非活动期卸载 Actor 参数')+(t.swap||t.adam&&s.backend!=='mega'?'':check('optimOff','采样与打分时卸载 Adam')+check('syncOff','同步前卸载 Adam'))+check('gradStay','非更新阶段保留梯度'))+
   (shared?sel('rollIdle','训练期 Rollout',{sleep:'Level 1 休眠 · 释放权重与 KV',weights:'只保留权重',live:'保留权重与 KV'},true):'')+(shared&&s.rollIdle==='sleep'?num('sleepExtra','休眠残留 GiB',0,1024,.001):'')+
   (s.backend==='fsdp'&&!mid&&!t.fused?remote('fsdp','situ','SiTU 分块行数',0):'')+num('actorExtra','更新预留 GiB',0,1024,.001))+
   section('batch','采样与轨迹',num('prompts','全局 Prompt 数')+num('samples','每条回复数')+num('prompt','Prompt 长度')+num('out','回复长度')+sel('buffer','轨迹驻留',{device:'设备常驻',host:'CPU 暂存'})+num('bucket','同步区 (GiB)',0,1024,'any'))+
   section('layers','策略与辅助模型',sel('ref','参考策略',{none:'关闭',offload:'按需加载',...(s.backend==='fsdp'?{cpu:'CPU 分层聚合'}:{}),keep:'常驻'})+sel('refBytes','参考精度',{2:'BF16',4:'FP32'})+sel('rewardBytes','奖励精度',{1:'INT8',2:'BF16',4:'FP32'})+(ppo?sel('criticBytes','Critic 状态',{16:'16 B / 参数',12:'12 B / 参数'}):'')+num('rewardB','奖励模型 (B)',0,10000,.01)+(ppo?num('criticB','Critic (B)',.01,10000,.01):'')+num('auxShard','辅助分片数')+num('auxWork','工作区 (GiB)',0,1024,.125));
 }else{
  let config=(inf?num('dp','数据并行 DP',1,1024):num('P','总卡数 P'))+num('cap','单卡容量 (GiB)',1,65536,.01);
  if(inf||mega)config+=num('tp','张量并行 TP')+num('pp','流水并行 PP');
  if(mega)config+=num('ep','专家并行 EP')+num('etp','专家张量 ETP')+num('mtp','MTP 层数',0,8)+num('microSteps','流水线微批数')+layoutInput('mega')+num('routeRows','实际接收行数',0,2147483647);
  if(!mega&&!inf)config+=num('ep','专家并行 EP')+num('efsdp','专家 EFSDP',0)+num('fs','稠密 FSDP',0)+num('mtp','MTP 层数',0,8)+'<span class="small wide">分片数填 0 自动使用最大分片组</span>'+sel('wrap','Wrap 粒度',{experts:'路由专家',layer:'整层 Decoder'})+num('prefetch','预取单元数',0,64)+(m.attention==='hybrid'&&s.wrap==='experts'?check('dimPad','按参数首维补齐'):'')+check('copyBuffers','聚合拆包与规约打包')+check('streamOverlap','上一单元跨流驻留')+(s.wrap==='experts'?num('groups','本地专家分组',1,m.E):'');
  if(inf)config+=num('ep','专家 EP',0,1048576,1,tips.ep+' 0 取 TP × DP，手动设置时须整除 TP × DP。')+num('shared','共享专家 TP',0)+field('layout','各流水段层数','<input id="param-layout" type="text" name="layout" placeholder="留空自动分配" value="'+s.layout.replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;')+'">',true);
  if(!inf)config+=num('cp','上下文并行 CP');
  let batch=mega?num('prompt','Prompt 长度',0)+num('out','Response 长度',0):num('seq',inf?'总上下文长度':'序列长度');
  if(inf)batch+=num('input','输入长度')+num('bs','实例总并发')+num('tokens','预填充块上限')+num('block','KV 块长度')+sel('pool','KV 分配',{live:'按需增长',full:'全量预分配'});
  else batch+=num('mb','微批量 MBS')+num('hccl','HCCL (MiB)',0)+(mega?'':num('chunk','分块批量',0));
  const types={bf16_fp16:'BF16 / FP16',fp8_int8:'FP8 / INT8',fp4_int4:'FP4 / INT4',mxfp8:'MXFP8',mxfp4:'MXFP4'};
  const opts=inf?sel('weight','推理精度组合',inferModes,true)+(quant?sel('scope','量化模块',{linear:'线性层 · 保留词表 16 位',expert:'仅路由专家',all:'线性层及词表'},true):'')+(['w4a8','int4','mixed'].includes(s.weight)?sel('groupSize','量化组大小',{32:32,64:64,128:128,256:256})+sel('scaleBytes','尺度字节',{1:'1 B',2:'2 B',4:'4 B'}):'')+sel('kv','KV 精度',types)+(!mid?sel('state','KDA 状态',{4:'FP32',2:'BF16'}):mid>0?sel('idx','索引精度',types):'')+(!mid?check('vision','加载视觉模块'):''):check('rec','全量重计算')+(!mega?check('cpu','FSDP2 整体 CPU 卸载'):'')+(mega?check('swap','MindSpeed 优化器换入换出'):'')+(s.swap?num('swapTimes','换入批次数'):!s.cpu?check('adam','Adam 卸载到 CPU'):'')+(mega?check('sp','序列并行 SP')+check('distOpt','分布式优化器')+(!s.swap&&s.adam?num('offloadPct','卸载比例 (%)',0,100):'')+check('entropy','计算 Entropy'):check('offload','激活卸载到 CPU')+check('gmm','分组矩阵乘 GMM')+check('reshard','前向后重新分片'))+num('runtime','训练框架 (GiB)',0,1024,.001);
  const prec=inf?'':section('layers','训练精度',sel('precision','权重与计算',trainModes,true)+sel('grad','梯度与规约',{2:'BF16 / FP16',4:'FP32'})+sel('moment','Adam 状态',{fp32:'FP32',bf:'BF16',int8:'8-bit'})+(!['fp32','full'].includes(s.precision)?sel('master','额外主权重',{fp32:'FP32',bf:'BF16',none:'不保留'},true):'')+(!mid?check('trainVision','计入视觉参数'):''));
  form=prec+(inf?section('tune','权重与缓存',opts):'')+section('split','并行配置',config)+section('batch',inf?'批次与上下文':'序列与批量',batch)+(inf?'':section('tune','显存优化',opts));
  if(inf)form+=section('tune','vLLM 缓存预算',sel('budgetMode','计算方式',{demand:'按负载需求',auto:'vLLM 自动分池'},true)+num('util','利用率比例',.001,1,.001)+num('initFree','启动空闲 GiB',0,65536,.01)+num('cacheBudget','固定池 (GiB)',0,65536,.001)+'<span class="wide small">按需模式不分池。vLLM 启动空闲填 0 跳过检查，自动池按 gpu_memory_utilization 分配。</span>')+section('layers','模块切分',num('att','注意力 TP',0)+num('outTP','O-Proj TP',0)+num('embed','词嵌入 TP',0)+num('head','LM Head TP',0)+'<span class="small wide">模块 TP 填 0 跟随全局 TP，填 1 表示复制。</span>')+section('train','推理运行时',num('graphs','ACLGraph 数',0)+num('graphGiB','图占用 GiB',0,1024,.001)+num('commMB','通信 (MiB)',0)+num('mc','MC² Max BS',0)+num('cann','框架 (GiB)',0,1024,.125)+num('os','系统 (GiB)',0,1024,.125)+num('work','工作区 (GiB)',0,1024,.125)+num('reserve','额外预留 (GiB)',0,1024,.125));
 }
 if(!rl){
  if(inf){
   form+=section('tune','算子与通信',num('graphMB','单图大小 (MiB)',0,1048576,.001)+num('domains','HCCL 域数',0)+num('reusedDomains','复用域数',0)+num('routeRows','实际接收行数',0,2147483647)+num('allocator','分配器空闲池 (GiB)',0,1024,.001)+check('mcEnabled','启用 MC² 缓冲')+
    (quant||s.weight==='mixed'?sel('zeroBytes','每组零点',{0:'对称 · 无',1:'1 B',2:'2 B'}):'')+((quant||['native','mixed'].includes(s.weight))?check('dequant','整层展开反量化'):''));
  }else{
   form+=section('layers','算子与通信',num('os','设备系统 (GiB)',0,1024,.001)+num('allocator','分配器空闲池 (GiB)',0,1024,.001)+num('domains','HCCL 域数',0)+num('reusedDomains','复用域数',0)+num('workspace','通用工作区 GiB',0,1024,.001)+num('moeWorkspace','MoE 工作区 GiB',0,1024,.001)+num('vocabWorkspace','词表工作区 GiB',0,1024,.001)+num('hotTokens','集中 token 数',0)+num('routePad','额外填充行数',0,2147483647)+
    (mega?num('gradBucket','独立梯度桶 (MiB)',0)+num('paramBucket','独立参数桶 (MiB)',0)+check('overlap','允许通信重叠'):num('routeRows','实际接收行数',0,2147483647)+check('entropy','计算 Entropy'))+
    (s.entropy?num('entropyChunk','熵分块行数',0):'')+check('eagerAttn','显式注意力矩阵 · eager')+check('fused','融合 '+m.gate)+(!s.fused?num('situ',m.gate+' 分块行数',0):''));
  }
 }
 form+=section('tune','容量规划',num('safety','安全余量 (%)',0,1000,.1)+'<span class="small">仅用于计算建议配置容量</span>');
 const inputs=$('inputs');
 if(opts.preserveSelectId&&inputs&&$('model-section')&&$('pick')&&$('form-fields')){
  $('model-badge').innerHTML=modelBadge;
  document.querySelector('#model-section .modelinfo').innerHTML=modelMeta;
  $('pick').value=String(mid);
  renderFormFields(form,opts.preserveSelectId);
 }else{
  $('workspace').innerHTML='<div class="layout"><aside id="inputs" class="panel sidebar"><button id="peek"></button>'+model+'<div id="form-fields">'+form+'</div></aside><div id="output" aria-live="polite"></div></div>';
 }
 $('peek').onclick=()=>$('output').scrollIntoView({behavior:'smooth'});
 $('pick').onchange=e=>{changeModel(+e.target.value);scheduleView({preserveSelectId:'pick'})};
 $('inputs').oninput=e=>{
  const a=e.target,k=a.name;if(!k)return;
  if(k!=='profile'&&((a.dataset.scope==='infer'||mode==='infer')&&!['initFree','util','cacheBudget','budgetMode','os','reserve','graphGiB','graphs','cap'].includes(k)||['prompts','samples','P'].includes(k)))clearProfile();
  if(a.dataset.scope){
   if(a.validity.valid)states[a.dataset.scope][k]=a.type==='checkbox'?a.checked:typeof defaults[a.dataset.scope][k]==='number'?+a.value:a.value;
   if(a.type==='checkbox')view();else update();return
  }
  if(a.validity.valid)s[k]=a.type==='checkbox'?a.checked:typeof defaults[mode][k]==='number'?+a.value:a.value;
  if(k==='backend'){lastTrain=s.backend;if(s.backend==='mega'&&s.ref==='cpu')s.ref='offload'}
  if(['rollIdle','swap','adam','budgetMode','wrap','backend','algorithm','placement','cpu','entropy','fused','precision','weight'].includes(k)){if(s.wrap==='layer')s.groups=1;if(a.tagName==='SELECT'&&a.id)scheduleView({preserveSelectId:a.id});else if(a.tagName==='SELECT')scheduleView();else view()}else update();
 };
 update();
}
function update(){
 const hovering=document.querySelector(".question:hover")||tipTarget;
 if(hovering?.isConnected)showTip(hovering);
 const m=models[mid],s=states[mode],invalid=$('inputs').querySelector(':invalid');
 const r=report=invalid?{err:invalid.labels[0].textContent+' 请填写 '+invalid.min+' 至 '+invalid.max+' 之间的有效数值，步长 '+invalid.step+'。'}:estimate(mode,m,s,states);
 $('export').disabled=!!r.err;
 $('peek').textContent=r.err?'查看配置错误':'单卡峰值   '+fmt(r.total)+' / '+r.cap+' GiB   ·   查看明细';
 $('peek').className=r.err||r.free<0?'bad':'';
 if(r.err){$('output').innerHTML='<div class="panel bad"><h2>'+icon('warn')+'请检查配置</h2><p style="margin-top:12px">'+r.err+'</p></div>'+architecture(m);return}
 r.stress=routingStress(mode,m,states,r);
 const {parts,total,free,pct}=r,over=free<0;
 const routingWarning=r.stress&&Math.max(r.stress.stress,r.stress.scoreStress||0)>r.stress.cap;
 const warn=over||r.blocked||r.limited||r.recommended>r.cap||routingWarning;
 const summary='<section class="panel"><div class="row"><h2>'+icon('train',20)+'昇腾 · 单卡显存预估</h2><span class="status '+(warn?'bad':'')+'">'+icon(warn?'warn':'ok',16)+(over?'超出容量':r.blocked?'初始化预算不足':r.limited?'缓存不足':r.recommended>r.cap?'安全余量不足':routingWarning?'极端路由超限':'估算未超限')+'</span></div>'+
 '<div class="kpis plan">'+[['理论显存',r.theory],['预计运行峰值',total],['建议配置容量',r.recommended]].map(([name,v],i)=>'<div><span>'+name+'</span><b class="'+(i===1?'major':'')+'">'+fmt(v)+'</b><small>GiB</small></div>').join('')+'</div>'+
 '<div class="line planline"><span>运行占比 '+pct.toFixed(1)+'% · '+(over?'超出 ':'剩余 ')+fmt(Math.abs(free))+' GiB</span><span>安全余量 '+r.safety+'%</span></div>'+
 '<div class="bar">'+parts.map((p,i)=>'<div title="'+p.label+' '+fmt(p.g)+' GiB" style="width:'+p.g/Math.max(total,r.cap)*100+'%;background:'+palette[i%palette.length]+'"></div>').join('')+'</div><div class="line"><span>'+r.split+'</span><span>'+(mode==='rl'?r.totalCards+' 卡 · 当前上限 ':r.totalCards+' 卡 × ')+r.cap+' GiB</span></div>'+'</section>';
 let start=0;
 const arcs=parts.map((p,i)=>{
  const v=p.g/total*100,seg=Math.max(.001,v-Math.min(.45,v*.17)),offset=start;start+=v;
  return !v?'':'<circle class="arc" data-arc="'+i+'" cx="110" cy="110" r="92" pathLength="100" fill="none" stroke="'+palette[i%palette.length]+'" stroke-width="27" stroke-dasharray="'+seg+' '+(100-seg)+'" stroke-dashoffset="'+(-offset)+'" transform="rotate(-90 110 110)"/>';
 }).join('');
 const donut='<div class="donut"><svg viewBox="0 0 220 220" role="img" aria-label="单卡显存各项占比">'+arcs+'</svg><div class="center" id="center"></div></div>';
 const expanded=[...$('output').querySelectorAll('details[open]')].map(x=>x.dataset.arc);
 const table='<div class="tbl"><div class="cols"><span>显存项</span><span>占用 (GiB)</span><span>占比</span></div>'+parts.map((p,i)=>'<details data-arc="'+i+'" '+(expanded.includes(''+i)?'open':'')+'><summary><span class="legend">'+dot(i)+p.label+'</span><b>'+fmt(p.g)+'</b><span>'+(100*p.g/total).toFixed(1)+'%</span>'+icon('down',15)+'</summary><p>'+p.formula+'</p></details>').join('')+'</div>';
 const breakdown='<section class="panel"><div class="row"><h2>'+icon('pie',20)+(mode==='rl'?'瓶颈阶段显存 · '+r.peakName:mode==='infer'?'峰值显存构成':'显存构成')+'</h2><button class="plain" id="expand">展开公式 '+icon('down',15)+'</button></div><div class="breakdown">'+donut+table+'</div>'+r.notes.map(t=>'<div class="note">'+t+'</div>').join('')+'</section>';
 $('output').innerHTML=summary+explainPlan(r)+budgetPanel(r)+reportPanels(r,m)+precisionPanel(m)+breakdown+architecture(m);
 function highlight(i){
  $('center').innerHTML='<span>'+(parts[i]?.label||'显存合计')+'</span><strong>'+fmt(parts[i]?.g??total)+'</strong><span>GiB</span>';
  document.querySelectorAll('.arc').forEach(x=>x.style.opacity=i===undefined||x.dataset.arc===i?1:.27);
 }
 highlight();
 document.querySelectorAll('[data-arc]').forEach(el=>{el.onmouseenter=()=>highlight(el.dataset.arc);el.onmouseleave=()=>highlight()});
 const all=[...document.querySelectorAll('.tbl details')];
 function title(){$('expand').innerHTML=(all.every(d=>d.open)?'收起公式':'展开公式')+icon('down',15)}
 $('expand').onclick=()=>{const open=!all.every(d=>d.open);all.forEach(d=>d.open=open)};
 all.forEach(d=>d.ontoggle=title);title();
}
function architecture(m){
 const info=[['总参数量',size(m)],['激活参数量',m.active+'B'],['隐藏维度',m.H],['注意力头',m.heads],['专家维度',m.R],['专家中间维度',m.I]];
 const types=m.id===0?['KDA','Gated MLA']:m.id<3?['CSA','HCA','仅滑窗']:['Dense FFN','MoE'];
 const ratios=KV_MODEL_DATA.models.find(x=>x.id===m.repo.toLowerCase())?.fields.compress_ratios;
 const layers=Array.from({length:m.L},(_,i)=>m.id===0?+((i+1)%4===0||i===92):m.id<3?[4,128,0].indexOf(ratios[i]):+(i>=m.dense));
 return '<section class="panel"><div class="row"><h2>'+icon('layers',20)+'模型结构</h2>'+link(m.url+'/blob/main/config.json','查看 config.json','small')+'</div><div class="metrics">'+info.map(([t,v])=>'<div><span>'+t+'</span><b>'+v+'</b></div>').join('')+'</div><div class="layers">'+layers.map((v,i)=>'<i title="第 '+(i+1)+' 层 · '+types[v]+'" style="background:'+palette[v]+'"></i>').join('')+'</div><div class="legendrow">'+types.map((t,i)=>'<span class="legend">'+dot(i)+t+' × '+layers.filter(l=>l===i).length+'</span>').join('')+'</div><div class="note">'+m.arch+' · '+m.name+' 的路由专家约 '+fmt(m.X/1e9)+'B，其他参数约 '+fmt(m.D/1e9)+'B。'+(m.attention==='dsa'?'21 层独立索引。':'')+'</div></section>';
}
function compare(){
 const k=compareMode,profile=states[k];
 compareRows=[['模型','总参数量','激活参数量','层数','专家 / Top-K','架构','运行峰值 GiB','理论 GiB','建议 GiB']];
 $('workspace').innerHTML='<section class="panel"><div class="row comptitle"><h2>'+icon('compare')+'模型显存对比</h2><div class="seg">'+['mega','fsdp','rl','infer'].map(v=>'<button data-compare="'+v+'" class="'+(k===v?'on':'')+'">'+labels[v]+'</button>').join('')+'</div></div><p class="small" style="margin:14px 0 20px">沿用当前配置，默认专家分片随模型适配 · '+(k==='rl'?profile.algorithm+' · '+labels[profile.backend]+' · '+(profile.placement==='shared'?'训推共卡':'训推异卡')+' · 按容量占比最高的卡池':(k==='infer'?profile.tp*profile.dp*profile.pp:profile.P)+' 卡 × '+profile.cap+' GiB · '+(k==='mega'?'TP '+profile.tp+' / PP '+profile.pp+' / EP '+profile.ep:k==='infer'?'TP '+profile.tp+' / DP '+profile.dp+' / PP '+profile.pp+' / 并发 '+profile.bs+' / 上下文 '+profile.seq:'Wrap '+profile.wrap+' / EP '+profile.ep+' / EFSDP '+(profile.efsdp||profile.P/profile.ep)))+' · 单卡峰值估算</p><div class="scroll"><table><thead><tr>'+compareRows[0].map(v=>'<th>'+v+'</th>').join('')+'<th></th></tr></thead><tbody>'+models.map(m=>{
  const cfg=compatibleProfiles(states,models[mid],m);
  const r=estimate(k,m,cfg[k],cfg);
  const row=[m.name,size(m),m.active+'B',m.L,m.E+' / '+m.K,m.arch,r.err||+r.total.toFixed(2),r.err?'—':+r.theory.toFixed(2),r.err?'—':+r.recommended.toFixed(2)];
  compareRows.push(row);
  return '<tr>'+row.map((v,i)=>'<td>'+(i===0?link(m.url,v):i===6&&!r.err?fmt(r.total)+(r.blocked?' · 初始化不足':r.limited?' · 缓存不足':'')+'<div class="mini"><i style="width:'+Math.min(r.pct,100)+'%;background:'+(r.free<0?'#ed779c':'var(--accent)')+'"></i></div>':v)+'</td>').join('')+'<td><button data-choose="'+m.id+'">载入模型</button></td></tr>';
 }).join('')+'</tbody></table></div><p class="note">进度条按单卡容量计算，粉色表示超出容量。建议容量按当前安全余量计算。</p></section>';
}
function exportData(){
 const cmp=mode==='compare',k=cmp?compareMode:mode,m=models[mid],s=states[k];
 const sheets=[{name:'配置',rows:[['参数','设定'],['计算方式',labels[k]],['模型',cmp?'全部模型':m.name],...Object.entries(s).map(([key,v])=>[key,typeof v==='boolean'?v?'开启':'关闭':v]),...(!cmp?[['config.json',m.url+'/blob/main/config.json']]:[])],columnWidths:[28,88]}];
 if(cmp)sheets.unshift({name:'模型对比',rows:compareRows,columnWidths:[26,17,17,12,18,24,36],freezeHeader:true});
 else sheets.unshift({name:'单卡显存',rows:[['显存项','占用 (GiB)','占比 (%)','计算口径'],...report.parts.map(p=>[p.label,+p.g.toFixed(5),+(p.g/report.total*100).toFixed(3),p.formula]),['预计运行峰值',report.total,100,report.split],['理论显存',report.theory],['建议配置容量',report.recommended,null,'安全余量 '+report.safety+'%'],['剩余容量',report.free],...report.notes.map(n=>['说明',null,null,n])],columnWidths:[24,20,14,100],freezeHeader:true});
 if(k==='rl')for(const id of [s.backend,'infer'])sheets.push({name:labels[id]+'基础配置',rows:[['参数','设定'],...Object.entries(states[id]).map(([key,v])=>[key,String(v)])],columnWidths:[28,48]});
 if(!cmp){
  sheets.push({name:'精度对比',rows:precisionRows(m,k,states),columnWidths:[35,32,18,18,18,15,17,17]});
  for(const [name,rows] of [...ledgerTables(report),...reportTables(report)])sheets.push({name,rows,freezeHeader:true,columnWidths:rows[0].map((v,i)=>v==='公式'?98:i?21:32)});
 }
 downloadXlsx(sheets,'MoE-Lab-'+(cmp?'comparison':m.repo)+'-'+k+'.xlsx');
}
function changeModel(id){
 const current=initialProfiles(models[mid]),next=initialProfiles(models[id]);
 const defaultParallel=['P','ep','tp','pp','cp','etp','trainLayout'].every(k=>states.mega[k]===current.mega[k]);
 const useDefault=states.rl.backend===current.rl.backend&&states.rl.ref===current.rl.ref;
 states=compatibleProfiles(states,models[mid],models[id]);mid=id;
 if(defaultParallel){states.mega.P=next.mega.P;states.mega.ep=next.mega.ep}
 if(useDefault){states.rl.backend=next.rl.backend;states.rl.ref=next.rl.ref;if(mode==='rl')lastTrain=states.rl.backend}
}
function clearProfile(){
 states.rl.profile=0;
 if($('param-profile'))$('param-profile').value=0;
}
function selectMode(name){
 if(states[name])compareMode=name;
 if(['rl','compare'].includes(name))editingRL=false;
 mode=name;if(['mega','fsdp'].includes(name))lastTrain=name;
 if(['eco','infer'].includes(name))lastInfer=name;
 view();
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.dataset.edit){editingRL=true;selectMode(b.dataset.edit);window.scrollTo(0,0);return}
 if(b.dataset.page&&b.dataset.page!==mode){selectMode(b.dataset.page);window.scrollTo(0,0)}
 if(b.dataset.compare){compareMode=b.dataset.compare;compare()}
 if(b.dataset.choose){changeModel(+b.dataset.choose);selectMode(compareMode);window.scrollTo(0,0)}
});
view();
