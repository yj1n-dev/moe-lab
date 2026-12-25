# MoE Lab

**[打开在线工具 →](https://yj1n-dev.github.io/moe-lab/)**　·　[计算原理](docs/architecture.md)　·　[开发与验证](CONTRIBUTING.md)

MoE Lab 用于大型 MoE 模型的训练、推理与强化学习资源规划。输入模型、卡数、并行度和目标负载，在浏览器中检查并行约束、比较各阶段的单卡显存，定位容量瓶颈。无需登录、安装软件或下载模型权重。

![MoE Lab 强化学习显存分析界面](docs/images/overview.png)

## 为什么开发这个工具

全尺寸 RL 训练往往需要在拿到集群前确定资源规模。按参数量估出的卡数，未必能同时满足专家数、注意力头和流水段的切分要求。模型能完成加载，也可能在打分或反向时超出设备容量。

MoE Lab 源于 Kimi K3、DeepSeek V4 Pro 和 GLM-5.2 的训练实践。工程设计使用全尺寸任务做独立校验。网页按模型结构、张量布局和运行时假设计算，不读取训练日志。它适合在申请资源前筛选拓扑，在试跑前确定重点观测阶段。

## 快速使用

1. 打开 [MoE Lab](https://yj1n-dev.github.io/moe-lab/)，选择「强化学习」、模型和训练后端，设置训推共卡或异卡。
2. 填写实际可见单卡容量、总卡数、并行策略、Prompt 数、回复数和长度。默认容量为 64 GiB。悬停或聚焦问号可查看参数含义。
3. 进入「配置训练」检查分片、精度、重计算和卸载，进入「配置推理」设置实例并行、并发与缓存。点击「返回强化学习」查看整轮结果。
4. 先检查并行约束和缓存缺口，再展开「分阶段显存」。修改一项配置，比较瓶颈阶段及容量变化。可导出 Excel 保存方案。

## 支持范围

| 模型 | 主干层数 | 关注的结构 |
|---|---:|---|
| Kimi K3 | 93 | KDA、Gated MLA、AttnRes、SiTU |
| DeepSeek V4 Pro | 61 | CSA、HCA、滑窗与压缩缓存 |
| DeepSeek V4 Flash | 43 | CSA、HCA、滑窗与压缩缓存 |
| GLM-5.2 | 78 | MLA、稀疏注意力与共享索引 |

| 功能 | 可比较的配置 |
|---|---|
| 训练 | FSDP / FSDP Turbo、Megatron / MindSpeed，TP、PP、CP、EP、ETP、EFSDP、非均匀流水段、重计算、CPU Offload、Swap |
| 推理 | 原始权重、BF16、FP16、W8A8、W4A8 等，KV 精度、实例并发、Prefill、Decode、vLLM 自动或固定分池 |
| 强化学习 | GRPO、PPO，共卡与异卡，权重同步、采样、策略打分、奖励、Actor 与 Critic 更新、休眠与残留 |
| 结果 | 理论显存、预计运行峰值、建议容量、分阶段与分层明细、同配置精度对比、模型对比 |

## 如何解读结果

训练计算分为 **1A 静态张量、1B 动态计算张量、2A 框架执行缓冲、2B 设备运行时开销**。每个执行窗口单独核算，强化学习调度根据资源驻留关系组合训练与推理结果。详见[计算原理与模型边界](docs/architecture.md)。

例如，增加 CP 可以减少部分训练激活。如果整轮峰值来自 Rollout 的 Prefill，降低训练侧显存并不会同步降低整轮峰值。还需要检查采样并发、缓存池和共卡驻留量。

**预计未超限不保证训练成功。** 路由偏斜、后端实现、通信重叠、图内存和分配器行为都可能影响实际峰值。请用目标环境的完整周期验证候选方案。工具不预测训练吞吐或集群时长。

## 项目结构

| 文件 | 职责 |
|---|---|
| `engine.js`、`weights.js`、`precision.js`、`profiles.js` | 模型、权重清单、精度、FSDP 和配置 |
| `tensors.js`、`megatron.js` | 算子形状、执行窗口、流水段和优化器 |
| `inference.js`、`rl.js` | 推理预算、卡池和 RL 生命周期 |
| `layout.html`、`style.css`、`ui.js`、`reports.js`、`help.js` | 交互、计算说明、可视化与导出 |
| `scripts/`、`test.mjs`、`build.mjs` | 模型快照、测试与静态站点构建 |

使用 Node.js 22+。主分支维护源码，GitHub Pages 从 `gh-pages` 分支发布。详见[开发说明](CONTRIBUTING.md)。

## 参考与致谢

- [Qwen Tools](https://github.com/zyang6/qwen-tools) 提供工具设计参考。
- [Eco-Sphere KV Cache Calculator](https://github.com/Eco-Sphere/kv-cache-calculator/tree/9853972797adef494b2d6665ddfe371ab77c80a4) 提供缓存计算引擎与模型数据。[Infer Memory Visualizer](https://github.com/Eco-Sphere/infer-memory-visualizer) 提供 Excel 导出与部分显存计算实现。
- 第三方代码的许可与来源见 [vendor/LICENSE](vendor/LICENSE) 和 [第三方声明](vendor/THIRD_PARTY_NOTICES.md)。
