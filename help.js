const tips={
 pick:'模型决定层数、专家数、词表大小和缓存布局。训练和本地推理共用选择，原版外部页面独立选择。',
 P:'训练池物理卡数。Megatron 要同时被 TP × PP 和 EP × PP 整除。FSDP 允许存在多个分片组副本。',
 cap:'单卡实际可用的物理显存总量，按 GiB 输入。运行时与系统预留会单独计入。',
 tp:'张量并行度。训练按 TP 切分稠密参数，推理用作各模块默认切分数。需与注意力头数兼容。',
 dp:'一个推理实例内的数据并行度。各副本分摊并发序列，单实例卡数为 DP × TP × PP。',
 pp:'流水并行度。训练均分静态参数，推理逐段分配层并查找峰值。输入嵌入在首段，输出头在末段。',
 ep:'专家并行度。每卡拥有每层专家数 ÷ EP 个专家。须整除专家数，不能再把 EP 乘入总卡数。',
 fs:'非路由参数的 FSDP 分片组大小。0 取全部训练卡，较小值会产生多个副本。',
 efsdp:'Expert FSDP。各 EP rank 持有的本地专家再跨多少张卡切分。0 自动取 P ÷ EP。EP × EFSDP 必须整除 P。增大它会减少常驻分片，但不减小聚合后的本地专家。',
 mtp:'附加预测层数。0 只训练文本主干。大于 0 按附加 MoE 层和共享词表模拟，需确认框架支持。',
 wrap:'决定聚合单元。按专家包裹可单独拆分本地专家，按整层包裹则连同当前层的非专家模块一起聚合。',
 prefetch:'当前单元以外提前聚合的单元数。按包裹顺序逐个叠加实际单元，反向按逆序。',
 groups:'把每个 EP rank 上的本地专家再分成几个独立包裹单元。只影响临时工作区，不增加物理并行度。需要框架支持。',
 prompt:'每条输入的 token 数。与回复长度相加得到训练序列长度。强化学习同时用于估算预填充缓存。',
 out:'每条回复最多生成的 token 数。更长的回复增加训练序列、解码缓存与轨迹数据。',
 seq:'每条样本的总 token 数，含输入与输出。推理用于最终解码缓存，FSDP 用于激活估算。',
 mb:'每个数据并行副本一次前向处理的样本数，影响激活及词表工作区，不等于全局批量。',
 hccl:'每个训练通信域的单向缓冲大小，按 MiB 输入，双缓冲按两倍计。',
 chunk:'FSDP 前向时进一步分块的样本数。0 沿用微批量，最大不能超过微批量。',
 rec:'假设全层重计算，按参考工具只保留一层入口激活。关闭时按全部层入口估算。',
 adam:'将 Adam 状态卸载到 CPU。Megatron 连同优化器的 FP32 主副本卸载。FSDP 的 FP32 参数仍保留。',
 entropy:'计算策略分布的熵时，按分块内概率与乘积两份 FP32 张量估算。',
 offload:'将激活转移至 CPU，设备侧按一层入口估计。未计主机内存与传输时延。',
 gmm:'按本地专家数计入 GMM 分组偏移。关闭时按非融合实现估算权重转置连续副本。门控输入、输出和梯度另按路由行数计算。',
 runtime:'训练进程上下文与框架常驻开销。设备系统、HCCL 与空闲池单独计算。',
 input:'单条序列在预填充阶段的输入长度。不能超过总上下文长度。',
 bs:'每个推理实例所有 DP 副本合计的最大在途序列数。单副本按向上取整分配。强化学习还受实际轨迹总数限制。',
 tokens:'每个 DP 副本一次预填充的 token 预算。用于分块预填充激活、专家工作区和 AttnRes。解码按本地并发估算。',
 block:'KV 按块分配，单条序列按此粒度向上对齐。',
 pool:'按需增长时预填充按输入长度计算，解码按总长度计算。全量预分配时两个阶段都保留完整缓存。',
 graphs:'捕获的计算图数量。乘以单图大小。若填写了实测总量则优先使用总量。',
 weight:'原始权重按官方 safetensors 张量的实际字节区间汇总，包含量化尺度。其他选项用于模拟重编码，非实际部署精度保证。',
 kv:'每个缓存元素的精度。改变主缓存字节数，不自动修改 KDA 状态或稀疏索引精度。',
 state:'KDA 每序列常驻的 128 × 128 递归状态精度。卷积历史仍按 BF16，状态按注意力头切分。',
 idx:'稀疏索引缓存的独立精度。单头索引缓存默认在 TP 卡间复制。',
 att:'注意力和索引投影的权重切分数，KDA 状态也按此切分。0 跟随 TP，1 表示复制。',
 outTP:'输出投影的独立切分数。0 跟随 TP，1 表示每卡持有完整副本。',
 shared:'非路由的共享专家按此数切分。0 跟随 TP，1 表示复制。它们不使用路由专家的 EP。',
 embed:'输入嵌入的词表切分数。0 跟随 TP，1 表示在首流水段各卡复制。',
 head:'输出头的独立切分数。0 跟随 TP，1 表示在末段每卡保留完整词表投影与末位 logits。',
 layout:'按流水段顺序用逗号分隔每段层数。例如 K3 的 PP 为 2 时可填 46,47。留空自动分配，余层放在前段。',
 vision:'将视觉编码器及投影权重放入首段并复制。视觉输入的额外激活需要自行补入工作区。',
 cann:'推理框架、CANN / PTA 等的常驻空间，单位 GiB，不含图与通信。',
 os:'设备系统预留。共卡计算中两套系统预留仅扣除重叠部分。',
 work:'推理中未由模型公式覆盖的额外算子工作区，含临时张量。只填可独立归因的额外工作区，勿重复填入整卡峰值。',
 reserve:'独立的推理常驻开销。请勿重复计入系统、分配器或建议容量余量。',
 commMB:'推理 TP、EP、PP 每个启用通信域的单向缓冲，按 MiB 计。另算 DP 与专家分发合并。',
 backend:'Actor 采用所选训练页的当前并行、精度和优化设置。训练序列长度由本页覆盖。',
 algorithm:'GRPO 使用组内奖励，无独立价值网络。PPO 增加 Critic 的参数、梯度、优化器和更新工作区。',
 placement:'共卡时 Actor 与 Rollout 复用同一批卡且分时执行。异卡时两个独立卡池分别判断是否超限。',
 prompts:'一次采样的全局提示词条数。乘每条的回复数得到本轮轨迹数。',
 samples:'每个提示词独立生成的回复条数，即组大小。增加它可能增加每卡轨迹缓存或采样轮数。',
 copies:'异卡时有几个独立 Rollout 引擎。每个引擎占用 TP × DP × PP 张卡，均分总轨迹。',
 ref:'参考策略用于 KL 或参考 logprob。可关闭、打分阶段加载或一直驻留。按相同拓扑的 BF16 模型估算。',
 criticB:'PPO 价值模型参数量，单位十亿。按每参数 12 B 常驻及更新时 4 B 梯度分片估算。',
 rewardB:'训练池的奖励模型总参数量，单位十亿，按 BF16 分片常驻。规则奖励或外置服务填 0。',
 auxShard:'奖励模型与 Critic 的独立分片数，须整除训练池卡数。按均匀切分近似。',
 auxWork:'奖励打分或 Critic 更新时单卡的额外工作区。两个阶段串行，不将二者相加。',
 bucket:'权重同步时，每卡传输、重排或量化临时缓冲的总峰值。异卡时发送和接收各计一份。',
 rollIdle:'训练与打分阶段，休眠释放推理模型与 KV，仅权重释放 KV，全驻留保留二者。运行时和图始终保留。',
 buffer:'设备驻留时按每训练 DP 副本持有的完整轨迹分配。CPU 暂存时只保留一个前向批量。',
 syncOff:'同步前把优化器状态移至 CPU。发送端保留 Actor 权重直至同步完成，临时传输桶单独计算。',
 gradStay:'开启后在非更新阶段也保留 Actor 梯度缓冲。适合使用持久梯度桶的实现。'
};
function question(key,title,tip=tips[key]){
 if(!tip)throw Error('Missing tooltip '+key);
 return '<button class="question" type="button" data-key="'+key+'" aria-label="'+title+'的说明" data-hint="'+tip+'">?</button>';
}
const tooltip=document.createElement('div');
tooltip.id='hoverhelp';tooltip.setAttribute('role','tooltip');tooltip.hidden=true;
document.body.appendChild(tooltip);
let tipTarget=null;
function hideTip(){
 tipTarget?.removeAttribute('aria-describedby');tipTarget=null;tooltip.hidden=true;
}
function showTip(el){
 hideTip();tipTarget=el;el.setAttribute('aria-describedby',tooltip.id);
 const key=el.dataset.key;
 const title=document.createElement('strong'),code=document.createElement('code'),desc=document.createElement('span');
 const param=parameterHint(key);
 title.textContent=param.type;
 for(const [i,piece] of param.text.split('.').entries()){
  if(i)code.append('.',document.createElement('wbr'));
  code.append(piece);
 }
 desc.textContent=el.dataset.hint;
 tooltip.replaceChildren(title,code,desc);tooltip.style.left='8px';tooltip.hidden=false;
 const box=el.getBoundingClientRect(),bounds=tooltip.getBoundingClientRect();
 tooltip.style.left=Math.max(8,Math.min(innerWidth-bounds.width-10,box.left-18))+'px';
 tooltip.style.top=Math.max(6,Math.min(innerHeight-bounds.height-6,box.top>bounds.height+14?box.top-bounds.height-8:box.bottom+8))+'px';
}
for(const ev of ['pointerover','focusin','click'])document.addEventListener(ev,e=>{
 const q=e.target.closest('.question');if(q){e.preventDefault();showTip(q)}else if(ev!=='pointerover')hideTip();
});
document.addEventListener('pointerout',e=>{if(e.pointerType!=='touch'&&e.target===tipTarget)hideTip()});
document.addEventListener('focusout',hideTip);
document.addEventListener('keydown',e=>{if(e.key==='Escape')hideTip()});
window.addEventListener('resize',hideTip);window.addEventListener('scroll',()=>{
 if(!tipTarget)return;
 if(tipTarget.matches(':hover')||tipTarget===document.activeElement)showTip(tipTarget);
 else hideTip();
},true);
Object.assign(tips,{
 precision:'原始精度保留文件中的混合压缩权重，按需展开到 BF16。反量化 BF16 在设备上按 2 B 驻留。FP32 分片用 FP32 保存主参数，计算仍用 BF16。FP8 混合按 BF16 权重和低精度激活模拟。',
 weight:'原始权重采用张量存储字节。反量化后线性层按 16 位驻留。W8A8 和 W4A8 分别用 8 位或 4 位权重，输入激活均为 8 位。A16 使用 16 位输入。KV、索引与归一化独立计算。',
 scope:'线性层覆盖专家、注意力投影及稠密 FFN。扩展到词表时包含嵌入与输出头。仅专家时其余线性层按 16 位。未量化的路由、归一化、视觉等保留原始格式。',
 groupSize:'每组共享一份 4 位量化尺度的参数个数。实际分组方向、填充与元数据视内核实现而定。',
 scaleBytes:'4 位量化每组的尺度字节。MXFP4 常用每 32 个参数配 1 B，此处也支持 2 B 尺度。',
 grad:'设备梯度与规约缓冲的元素宽度。BF16、FP16 都为 2 B，FP32 为 4 B。低精度规约不保证梯度累加也同精度。',
 master:'优化器额外保留的主权重。若参数本身以 FP32 驻留，不再加算 FP32 主副本。Adam 卸载时主副本也随之卸载。',
 moment:'Adam 一阶与二阶矩的保存格式。8 位按两个 8 位状态以及每 256 项 8 B 元数据近似。',
 trainVision:'训练时加入视觉塔和投影参数。图片编码中间张量及图文融合长度仍需按实际样本另行预留。',
 cp:'上下文并行度。CP 分割层内处理的序列长度，也减少独立数据组数。词表 logits 按汇聚后完整长度计，不将全部显存除以 CP。',
 cpu:'模拟 FSDP2 CPUOffloadPolicy。主机保存参数、梯度与优化器分片。设备保留活动单元聚合、规约和前向缓冲。主机内存另计。',
 actorExtra:'只补入 Actor 更新阶段的额外框架分配。按需填写模型未覆盖的额外工作区，避免重复预留。',
 refBytes:'参考策略采用独立精度，按 Actor 切分方式计算复制量。按需加载时只在参考策略打分阶段计入。',
 rewardBytes:'奖励模型每个参数的近似字节数。设置为 8 位时未另加量化元数据。',
 criticBytes:'每个 Critic 参数合计的权重、优化器和梯度字节。16 B 为 FP32 参数、梯度和两份矩，12 B 假设参数或状态另有节省。',
 mc:'每个 DP 副本的 MC² 通信缓冲批量上限，填 0 使用本地实际并发。跨实例不重复计数。',
 cacheBudget:'显式池按实际分配记账，未服务的需求单列。',
 rec:'采用分层重计算，每层保留一份入口。关闭时另存注意力、路由和前馈中间量，激活卸载后只计当前入口和临时量。',
 adam:'将 Adam 的矩和额外主权重卸载到主机。FSDP2 启用 CPU 整体卸载时该选项自动生效。',
});
Object.assign(tips,{
 cp:'上下文并行 CP。仅切分层内序列和部分激活，分组数为训练数据并行规模 ÷ CP。CP 不会把参数、完整 logits 或 Rollout 的 KV 等比缩小。',
 cap:'默认按昇腾 64 GiB 规划。实际运行请填 NPU 日志的 total capacity。共卡两阶段按同一容量计算。',
 util:'vLLM 的 gpu_memory_utilization，填 0 到 1 之间的比例。自动模式用整卡可见容量乘此比例，再减去非缓存 profile。它只影响初始化预算，不限制整卡运行峰值。',
 budgetMode:'按需估算只计目标负载所需缓存。vLLM 自动分池模拟启动时按利用率分配的缓存池，指定固定池时优先使用指定值。强化学习有独立设置。',
 cacheBudget:'对应 kv_cache_memory_bytes，单位换算为 GiB。填 0 跟随所选模式，正值覆盖 gpu_memory_utilization。池不足可能导致调度抢占或启动失败。',
 profile:'vLLM profiling 的非 KV 总量，包含权重、峰值激活与非框架增量。填 0 使用公式估算。仅用于分池，勿重复计入整卡。改动输入或回复长度后保留手动值。',
 paramOff:'param_offload 在 Actor 不活跃时卸载权重分片。评分、更新和同步需要重新加载。整体 CPU 卸载开启时按 FSDP2 策略处理。',
 optimOff:'optimizer_offload 在采样及打分时释放优化器状态，更新时重新载入。若已选择常驻 CPU 则不会重复扣减。',
 situ:'Kimi SiTU eager 回退时，限制每次转 FP32 的 token 行数。0 表示不分块，需使用支持该分块方式的实现。只影响临时区，路由偏斜、动态组批和反向峰值另有影响。',
 ref:'按需加载只在参考打分时保留完整本地分片。FSDP CPU 策略按层聚合，仅计工作区。常驻保留一份独立权重。'
});
Object.assign(tips,{
 initFree:'设备初始化时的空闲量，0 表示未知。部分 vLLM-Ascend 版本 在分配缓存前检查启动空闲是否小于可见容量 × 利用率。固定池不改变该版本的启动检查。',
 graphGiB:'填写实测 NPU graph memory 可替代按 ACLGraph 数量估算的图开销。填 0 时使用图数推算。它在初始化分池之后计入设备占用。'
});

// Resolve when the tooltip opens so linked controls and backend changes use
// current values. Only direct CLI / configuration mappings show assignments.
function parameterHint(key){
 const rl=mode==='rl',inf=mode==='infer',mega=(rl?states.rl.backend:mode)==='mega';
 const el=key==='pick'?$('pick'):$('param-'+key);
 const cfg=states[el?.dataset.scope||mode];
 const value=cfg?.[key],display=el?.selectedOptions?.[0]?.textContent??(typeof value==='boolean'?value?'开启':'关闭':el?.value??value);
 const a='actor_rollout_ref.actor.',u='actor_rollout_ref.rollout.',f=a+'fsdp_config.',turbo=f+'turbo_config.',dist=turbo+'distributed.',mg=a+'megatron.',model='actor_rollout_ref.model.';
 const train=mega?mg:f;
 const opt=a+'optim.override_optimizer_config.';
 const bool=x=>x?'True':'False';
 const direct=(path,v=value)=>({type:'verl 配置',text:path+'='+(typeof v==='boolean'?bool(v):v)});
 const cli=(flag,v=value)=>({type:'vLLM 参数',text:'--'+flag+' '+v});
 const related=(text,type='相关参数')=>({type,text});
 const local=(note='由本工具估算，无统一启动参数')=>related(key+' · '+display+'\n'+note,'工具估算项');
 const engine=(field,flag,v=value)=>inf?related('--'+flag+' '+v+'\n'+u+field+'='+v,'vLLM / verl Rollout'):direct(u+field,v);
 switch(key){
  case 'pick':return related(model+'path\nvLLM · --model\n'+models[mid].url.split('huggingface.co/')[1]);
  case 'P':return related('trainer.nnodes × trainer.n_gpus_per_node = '+value,'训练卡数');
  case 'cap':return local('按设备可见 total capacity 填写，单位 GiB');
  case 'backend':return mega?related(a+'strategy=megatron\nMindSpeed · '+a+'strategy=mindspeed\n分支适配时将 actor.megatron 换为 actor.mindspeed。'):direct(a+'strategy','fsdp_turbo');
  case 'algorithm':return related('algorithm.adv_estimator='+ (value==='GRPO'?'grpo':'gae')+'\nPPO 还需配置 critic 模型');
  case 'placement':return related('actor_rollout_ref.hybrid_engine\n异卡需另行划分资源池');
  case 'swap':return direct(a+'mindspeed.mcore_kwargs.swap_optimizer');
  case 'swapTimes':return direct(a+'mindspeed.mcore_kwargs.swap_optimizer_times');
  case 'trainLayout':return related(mg+'override_transformer_config.pipeline_model_parallel_layout\n'+a+'mindspeed.mcore_kwargs.num_layer_list','流水段配置');
  case 'etp':return direct(mg+'expert_tensor_parallel_size');
  case 'distOpt':return direct(mg+'use_distributed_optimizer');
  case 'sp':return direct(mg+'sequence_parallel');
  case 'microSteps':return related('global_batch_size ÷ (micro_batch_size × DP) = '+value,'Megatron 微批数量');
  case 'offloadPct':return direct(opt+'optimizer_offload_fraction',value/100);
  case 'sleepExtra':return local('vLLM worker.sleep 后对照同卡 mem_get_info，扣除已计运行时');
  case 'moeWorkspace':case 'vocabWorkspace':case 'workspace':return local('对应 aclnn 算子的 GetWorkspaceSize 返回值，字节除以 2³⁰');
  case 'dimPad':return local('native fully_shard 的 Shard(0) 与 fully_shard_parallel_size');
  case 'copyBuffers':return local('核对 foreach_all_gather_copy_out 与 foreach_reduce 缓冲实现');
  case 'streamOverlap':return local('按 AllGather / ReduceScatter 实际流时间线设置');
  case 'reusedDomains':return local('检查 HCCL 通信域实际共享的缓冲对');
  case 'hotTokens':return local('用 top_k_index 统计每个发送端集中到本地专家的 token');
  case 'routePad':return local('GMM 首维减去 output_splits 合计，核对专家容量填充');
  case 'routeRows':return local('检查每个 EP rank 的 tokens_per_expert 合计');
  case 'cp':return direct(mega?mg+'context_parallel_size':dist+'ulysses_parallel_size');
  case 'fs':return direct(dist+'fully_shard_parallel_size',value||cfg.P);
  case 'efsdp':return direct(dist+'expert_fully_shard_parallel_size',value||cfg.P/cfg.ep);
  case 'ep':return inf?related('--enable-expert-parallel\n'+u+'expert_parallel_size='+(value||cfg.tp*cfg.dp)+'\n部分后端要求 EP = TP × DP'):direct(mega?mg+'expert_model_parallel_size':dist+'expert_parallel_size');
  case 'tp':return inf?engine('tensor_model_parallel_size','tensor-parallel-size'):direct(mg+'tensor_model_parallel_size');
  case 'pp':return inf?engine('pipeline_model_parallel_size','pipeline-parallel-size'):direct(mg+'pipeline_model_parallel_size');
  case 'dp':return engine('data_parallel_size','data-parallel-size');
  case 'prompts':return direct('data.train_batch_size');
  case 'samples':return direct(u+'n');
  case 'prompt':return direct('data.max_prompt_length');
  case 'out':return direct('data.max_response_length');
  case 'input':return related('请求输入的 token 数\nRL · data.max_prompt_length','请求参数');
  case 'seq':return inf?engine('max_model_len','max-model-len'):related('data.max_prompt_length + data.max_response_length = '+value);
  case 'mb':return direct(a+'ppo_micro_batch_size_per_gpu');
  case 'bucket':return direct(u+'checkpoint_engine.update_weights_bucket_megabytes',value*1024);
  case 'bs':return engine('max_num_seqs','max-num-seqs',Math.ceil(value/states.infer.dp));
  case 'tokens':return engine('max_num_batched_tokens','max-num-batched-tokens');
  case 'block':return cli('block-size');
  case 'util':return engine('gpu_memory_utilization','gpu-memory-utilization');
  case 'cacheBudget':return related((inf?'--kv-cache-memory-bytes':u+'engine_kwargs.vllm.kv_cache_memory_bytes')+(value?(inf?' ':'=')+Math.round(value*Gi):'\n自动分池时不指定字节数'));
  case 'profile':return local('取 profiling 中的 non_kv_cache_memory，单位 GiB');
  case 'initFree':return local('取引擎初始化时的 free_memory，单位 GiB');
  case 'graphGiB':return local('取 NPU graph memory，单位 GiB');
  case 'syncOff':return local('与 '+train+'optimizer_offload 及同步前的卸载时序有关');
  case 'gradStay':return local('检查训练引擎的持久梯度缓冲与 zero_grad 策略');
  case 'groups':return local('修改本地专家分组和 FSDP 包裹边界');
  case 'chunk':return local('调整前向分块的样本数，按实际实现填写');
  case 'graphs':return related('--compilation-config\ncudagraph_capture_sizes 的长度','图捕获设置');
  case 'cpu':return direct(f+'offload_policy');
  case 'paramOff':return direct(train+'param_offload');
  case 'optimOff':return direct(train+'optimizer_offload');
  case 'adam':if(mega)return direct(opt+'optimizer_cpu_offload');return related(train+'optimizer_offload\n优化器常驻 CPU 还取决于引擎实现');
  case 'offload':return direct(model+'enable_activation_offload');
  case 'rec':return mega?related(mg+'override_transformer_config.recompute_granularity\n全层重算可选 full'):direct(turbo+'memory.recompute');
  case 'prefetch':return related(['forward','backward'].map(k=>dist+'fsdp_plan.num_to_'+k+'_prefetch='+value).join('\n'),'FSDP Turbo 配置');
  case 'wrap':return related(f+'wrap_policy\n专家模块的包裹边界取决于模型实现');
  case 'gmm':return related('moe_grouped_gemm\n本项模拟分组矩阵乘工作区，部分引擎由内核选择');
  case 'situ':if(!value)return local('选择未分块的 eager 实现，分块补丁内环境变量设为 0 会恢复默认值');if(mid)return local('门控算子实际分块行数');return related('FSDP_TURBO_SITU_GLU_CHUNK_TOKENS='+value,'支持分块实现时的环境变量');
  case 'entropyChunk':return related(a+'entropy_from_logits_with_chunking='+bool(value>0)+(value?'\n'+a+'entropy_from_logits_chunk_size='+value:''));
  case 'entropy':return related(a+'calculate_entropy='+bool(value));
  case 'domains':return local('统计独立 HCCL 通信域，0 由拓扑推算');
  case 'gradBucket':case 'paramBucket':case 'overlap':return local('Megatron DDP 的 bucket_size、overlap_grad_reduce 和 overlap_param_gather，按实现核对独立副本');
  case 'reshard':return direct(f+'reshard_after_forward');
  case 'eagerAttn':return related('attn_implementation · eager / flash_attention_2','实际注意力实现');
  case 'fused':return local('检查 SiTU / SwiGLU 实际执行的算子路径');
  case 'mcEnabled':return local('按 vLLM-Ascend 的通信后端与 MC² 使用情况选择');
  case 'hccl':case 'commMB':return related('HCCL_BUFFSIZE='+value,'昇腾环境变量 · MiB');
  case 'rollIdle':return related(u+'enable_sleep_mode\n'+u+'free_cache_engine\n仅保留权重需要引擎支持分阶段唤醒');
  case 'ref':if(mega)return related('actor_rollout_ref.ref.megatron.param_offload\n参考模型的加载时机由执行流程决定');return related('actor_rollout_ref.ref.fsdp_config.param_offload\n是否使用参考策略取决于 KL 配置','参考策略 · FSDP');
  case 'refBytes':if(mega)return related('actor_rollout_ref.ref.megatron.dtype\n'+display);return related('actor_rollout_ref.ref.fsdp_config.model_dtype\n'+display,'参考策略 · FSDP');
  case 'precision':return related((mega?mg+'dtype':f+'model_dtype\n'+f+'dtype')+'\n'+display);
  case 'grad':return mega?related(mg+'override_ddp_config.grad_reduce_in_fp32'):direct(dist+'fsdp_plan.reduce_dtype',value===2?'bf16':'fp32');
  case 'weight':return related((inf?'--dtype · --quantization':u+'dtype\n'+u+'quantization')+'\n'+display);
  case 'kv':return related('--kv-cache-dtype\n'+display+'，可选格式取决于后端');
  case 'layout':return value?related('VLLM_PP_LAYER_PARTITION='+value,'vLLM 环境变量'):related('VLLM_PP_LAYER_PARTITION\n留空使用默认分配','vLLM 环境变量');
  case 'groupSize':case 'scaleBytes':case 'scope':return local('由量化权重的 quantization_config 和打包格式决定');
  case 'att':case 'outTP':case 'embed':case 'head':case 'shared':return local('默认跟随 --tensor-parallel-size，独立切分需模型实现支持');
  case 'vision':case 'trainVision':return local('由模型架构和视觉模块的加载策略决定');
  case 'idx':case 'state':return local('由缓存格式及后端实现决定');
  case 'criticB':case 'rewardB':return local('按所选模型的参数量填写，单位为十亿');
  case 'moment':case 'master':return local('取决于优化器状态和主权重存储格式');

  case 'mtp':return related('config.json · num_nextn_predict_layers\n此处手动模拟额外预测层数');
  case 'copies':return local('由推理资源池卡数 ÷ (TP × DP × PP) 决定');
  case 'budgetMode':return local('自动模式使用 --gpu-memory-utilization');
  default:return local();
 }
}
Object.assign(tips,{
 trainLayout:'按执行顺序填写每段层数。支持逗号分隔或简单的 Megatron 布局表达式，E 为嵌入，L 为输出头。层数之和须等于完整主干层数。留空时将余层从首段开始分配。',
 sp:'在 TP 组内切分保存的激活，降低每卡保存的隐藏态大小。CP 仍单独切分序列。',
 etp:'每个本地专家内部参与张量并行的卡数。单卡专家权重按 EP × ETP 切分。总卡数需能整除 PP × EP × ETP。',
 distOpt:'分布式优化器分别按稠密数据组和专家数据组切分主权重与 Adam 状态。关闭时各副本独立保存。',
 offloadPct:'优化器状态和主副本移到 CPU 的百分比。50 对应 optimizer_offload_fraction=0.5。仅影响更新时常驻的状态。',
 microSteps:'一次更新中每条流水线处理的微批数。按非交错 1F1B 调度估算各段需要同时保存几份激活。',
 cp:'CP 切分序列并减少独立数据组数。Megatron 的末段词表按 CP 局部长度算，FSDP 打分按汇聚后的长度算。参数与 Rollout 缓存不会跟随 CP 等比缩小。'
});

Object.assign(tips,{
 swap:'MindSpeed 分批将 Adam 主副本和矩换回设备更新。与整体优化器 CPU 卸载分开计算，启用时以分批换入换出为准。',
 swapTimes:'对应 --swap-optimizer-times。批次数越多，每批换入的张量一般越小。实际峰值还受大参数和传输重叠影响。'
});

Object.assign(tips,{
 reshard:'前向结束后释放聚合权重，反向再聚合。关闭时按保持所有已展开权重的上界估算。',
 eagerAttn:'显式存放注意力分数、FP32 Softmax 及回转概率。按稠密上界计，使用融合分块内核时关闭。KDA 不展开平方矩阵。',
 safety:'建议容量 = 预计运行峰值 × (1 + 百分比 / 100)。只影响规划建议，各页面独立设置。',
 graphMB:'未指定图总量时，填一张图的独立分配量。存在共享池时建议直接填写图占用总量。0 跳过。',
 domains:'独立通信域数量。每域按 2 × HCCL_BUFFSIZE 计。0 从并行拓扑估算，共享通信池时请调整。',
 allocator:'仅填同一时刻空闲且无法被当前工作负载复用的缓存池字节折合 GiB。不能把 reserved 全量再加到 allocated 上。',
 workspace:'由 CANN 算子查询或独立测量的额外临时区，0 不额外计入。避免重复包含已列出的张量。',
 gradBucket:'仅填独立分配的梯度通信缓冲。扁平梯度的视图填 0。',
 paramBucket:'仅填独立分配的参数通信缓冲。复用现有参数存储时填 0。',
 overlap:'独立参数桶与梯度桶重叠时相加，关闭时取大值。优化器换入同时在卡批数分别为 2 或 1。',
 entropyChunk:'一次计算熵的 token 行数。0 表示全量，按 softmax 结果和乘积两个 FP32 临时张量计。',
 fused:'融合路径保留门控输入，非融合路径显式计入 FP32 转换。是否可用取决于实际内核。',
 situ:'非融合 SiTU 或 SwiGLU 临时 FP32 中间量的行数上限。0 表示整批。不缩小已为反向保存的整层输入。',
 mcEnabled:'是否为专家通信分配 MC² 双缓冲。按本地并发或 MC² Max BS 计算。',
 zeroBytes:'每个量化组独立保存的 Zero Point 字节数，对称量化通常为 0。',
 dequant:'开启时按单层本地低精度权重完整展开为 BF16。融合内核只在片上解包时关闭。',
 os:'系统级显存。共卡时只计一次，以训练页设置为准。'
});

Object.assign(tips,{
 routeRows:'本 rank 在一个热点层实际接收的路由行数，未含额外填充。正值覆盖集中 token 设置，0 采用推导值。已含填充时把额外行数设为 0。',
 routePad:'额外分配的无效行总量，仅扩大专家计算与相关缓冲，默认 0。不要重复计入接收行数。',
 hotTokens:'假设每个发送端有这么多个 token 选中尽可能多的本地专家，其他 token 均衡分配。0 为均衡情形。只用于压力推演。',
 dimPad:'混合注意力模型按权重文件头逐张量计算 ceil(首维 ÷ 分片数) × 分片数，窄投影也补齐。若使用扁平化分片可关闭。',
 copyBuffers:'原生 FSDP2 近似。单独比较 AllGather 平坦结果与拆包输出、规约输入与原梯度的共存峰值，不叠加当前算子临时区。',
 streamOverlap:'压力假设。上一单元的聚合输出或规约输入延迟释放一个计算窗口。默认按及时释放。',
 reusedDomains:'不另分配缓冲对的通信域数量。独立域数为总数扣除复用数，有通信时至少保留一对。',
 sleepExtra:'仅计共卡休眠时额外残留的显存，排除已列的框架、图、通信、分配器、权重和 KV。0 表示无额外输入。',
 moeWorkspace:'MoE 算子独立临时区，正值替代该阶段的通用工作区。0 沿用通用设置。',
 vocabWorkspace:'词表投影、熵和损失算子的独立临时区，正值替代通用工作区。0 沿用通用设置。'
});
