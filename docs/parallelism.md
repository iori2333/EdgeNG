# 组件级并行规划与 DeviceMesh 设计

> 状态：已落地（Phase A–D 完成；面向 1–2 卡的组件级并行计划、子组通信、非对称切分与 CLI/Recipe 集成均已实测通过；4+ 卡 `AllToAll` 与 LLM `PP` 阶段接力按需增量扩展）。

本文档定义 EdgeNG 面向现代混合模型（MoE、混合注意力、多模态视觉塔、MTP 推测层、Host RAM 查表）的通用并行抽象，解决当前按单一 `world_size` 硬编码切分策略以及传统全局 `--tp/--dp/--ep/--pp` 表达力不足的问题，同时保证推理热路径零性能退化。

---

## 1. 背景与问题

### 1.1 当前实现的耦合点
在当前版本中，多卡并行策略隐式耦合于单一整数 `world_size = device_ids.size()`：
- 权重加载（如 `weight_loader.cu`）直接按 `world_size` 均分 `num_experts`、`num_key_value_heads`、`linear_num_key_heads` 与 `vocab_size`；
- 前向执行（如 `runner.cu`）在多处以 `comm->world_size() > 1` 隐式假设“多卡即 Attention=TP、MoE=EP、SharedExpert=Replicated、LMHead=TP、ViT=PP”；
- `ICommunicator` 仅维护单个全局通信域，无法为不同组件绑定不同的设备子集；
- 显存规划与 `edgeng inspect` 需各自复制一份隐式切分公式，难以扩展至不同卡数或非对称配置。

### 1.2 为何传统全局 `--tp / --dp / --ep / --pp` 不再适用
现代推理模型内部包含计算访存比、通信形态与显存分布截然不同的多个子模块，同一部署下各组件的最优并行方式并不一致。以 `Qwen4-35B-A3B-NVFP4` 为例：
- **Embedding / PLE 表**：放置于 `Host RAM`（pinned UVA / mmap 零显存）；
- **27L ViT 视觉塔**：在无 P2P 的 PCIe 双卡上应使用 `PP2`（层间仅 1 次传输），而 `TP2` 会引入 55 次 PCIe AllReduce 导致通信反超计算；
- **Full Attention（`num_kv_heads = 2`）与 GDN Linear Attention（32 V-heads）**：2 卡下均为 `TP2`，但扩展到 4 卡时，全局 `TP=4` 会因 `num_kv_heads = 2` 导致 KV Cache 复制，而组件级策略可配置为 `FullAttn = DP2×TP2`、`GDN = TP4`；
- **Routed MoE 与 Shared Expert**：Routed MoE 采用 `EP` 切分专家，Shared Expert 采用 `Replicated` 以与卡间 AllReduce 硬件重叠；
- **LMHead / Draft LMHead**：采用词表 `TP` 切分 + 轻量 Top-K 通信包；
- **MTP 层**：可独立选择并行域或单卡部署。

因此，并行配置应从“全局单一维度参数”演进为“物理设备拓扑（`DeviceMesh`）+ 组件级声明式计划（`ParallelPlan`）”。

---

## 2. 核心抽象（`packages/core/` 通用 SPI）

以下抽象归属 `packages/core/include/edgeng/spi/parallel.h`（完全模型无关，不引入任何特定模型或架构依赖）：

### 2.1 `DeviceMesh` 与 `CommGroup`
- **`DeviceMesh`**：封装物理计算与存储资源拓扑：
  - `gpu_devices[]`：可用 GPU 列表及每卡显存总量/可用量、SM 架构；
  - `interconnect`：卡间 P2P / PCIe / NVLink 连通矩阵与带宽估计；
  - `host_ram_bytes`：可用主机内存与 pinned/UVA 能力。
- **`CommGroup` & `CommGroupManager`**：
  - 按任意设备子集（例如 `{0, 1}`、`{0, 1, 2, 3}`、`{0, 2}`、`{0}`）按需创建并缓存通信子组：`{group_id, global_ranks[], local_rank, group_size, ICommunicator* comm}`；
  - 当 `group_size == 1` 时，`comm == nullptr`，热路径自动跳过一切通信核；
  - 扩展 `ICommunicator` 工厂支持在任意 `device_ids` 子集上实例化（而非固定绑定全局所有 GPU）。

### 2.2 组件级切分原语：`ComponentSpec` 与 `ParallelPlan`
- **`ParallelMode`**：
  - `Single`：驻留单个设备（`ranks = [r]`）；
  - `Replicated`：在设备组内全量复制（如与 AllReduce 重叠的 Shared Expert）；
  - `TP`：张量并行（头维 / 隐藏维 / 词表维切分，绑定 `tp_group`）；
  - `EP`：专家并行（支持均匀切分或异构卡显式 `experts_per_rank` 权重数组，绑定 `ep_group`）；
  - `PP`：流水线并行（按 `stages: [[ranks...], ...]` 与可选 `stage_layers` 切分层段，阶段间执行激活接力）；
  - `DP`：数据并行（请求/批维独立执行，绑定 `dp_group`）；
  - 组合模式：`DPxTP`（如 4 卡上 `dp=2, tp=2` 的注意力层）、`EPxTP`（大 MoE 场景）；
  - 主机侧放置：`HostUva`（pinned mapped UVA 零显存驻留）、`HostMmap`（页缓存 mmap 查表）。
- **`ParallelPlan`**：
  - 以模型无关的字符串键值表 `std::unordered_map<std::string, ComponentSpec>` 承载各语义组件配置，挂接至 `ServingEngineConfig`；
  - 当 `ParallelPlan` 为空（默认）时，由具体模型插件根据探测到的 `DeviceMesh` 自动合成默认最优计划。

---

## 3. 零热路径开销机制：Init 期静态编译为 `RankShardDesc`

为保证可配置化后推理吞吐与延迟与手写专化路径完全一致，所有策略决策均在 `init()` 期一次性完成：

```text
[User / Recipe ParallelPlan]  (or empty -> Model Plugin Auto-Planner)
            +
       [DeviceMesh]  +  [ModelConfig]
            |
            v  (init() 期一次性校验与解析)
    resolve_parallel_plan()
            |
            v
   Per-Rank `RankShardDesc` (单一真相源，扁平只读结构体)
    ├── 精确切片区间: q_heads[b,e), kv_heads[b,e), experts[b,e), vocab[b,e), vit_layers[b,e)
    ├── 绑定通信子组: attn_comm, moe_comm, lm_comm, pp_prev/pp_next (单卡时为 nullptr)
    └── 边界转换枚举: attn_out_op, moe_out_op, logits_op
            |
            +---> Weight Loader (仅按 [begin, end) 切片加载，不再硬编码 world_size)
            +---> Two-Phase Memory Planner & `edgeng inspect` (统一显存计算公式)
            +---> Runner / CUDA Graph Capture (捕获期求值一次，生成静态 Graph 节点)
```

关键不变式：
1. **热路径零动态分发**：`runner` 中对 `desc.attn_comm != nullptr` 或 `desc.moe_out_op` 的判断仅在 CUDA Graph 捕获阶段执行一次；捕获后的 `cudaGraphExec_t` 节点序列与硬编码专化路径完全一致，运行时开销为 `0`。
2. **单一真相源**：权重加载器、视觉编码器、显存预算规划器以及 Python 侧 `edgeng inspect` 均基于同一套 `RankShardDesc` 切分规则计算每卡参数量与 KV 预算，避免多处公式漂移。
3. **Fail-Fast 校验**：若用户请求的组合超出当前算子或模型约束（如 `num_kv_heads % attn_tp != 0`，或某算子尚未实现指定组合），在 `init()` 阶段明确报错并给出可行建议。

---

## 4. 组件边界转换（Boundary Transitions）

异构并行组件之间的数据布局衔接统一抽象为由 `(src_spec, dst_spec)` 唯一决定的边界转换 `TransitionOp`，使单层算子仅关心本 rank 局部张量形状：

| 上游组件布局 (`src`) | 下游组件布局 (`dst`) | 边界转换 (`TransitionOp`) | 说明 |
| :--- | :--- | :--- | :--- |
| `TP(G)` | `Replicated(G)` | `AllReduce(G)` | 标准 Attention / Dense FFN 输出归约 |
| `EP(G)` + 并行 `Replicated(G)` | `Replicated(G)` | `SplitPush(G) \|\| SharedBranch -> WaitReduce(G)` | 当前 Shared Expert 与 MoE PCIe AllReduce 重叠路径 |
| `DP(G_dp)×TP(G_tp)` | `EP(G_all)` | `AllToAll(G_all)` dispatch / combine | 4+ 卡 `DP-Attn + EP-MoE` 跨组 token 路由与回传 |
| `PP(stage i)` | `PP(stage i+1)` | `StageHandoff(i -> i+1)` | P2P 直拷或无 P2P 下的 pinned host 接力（与当前 ViT PP2 一致） |
| `TP(G)` Vocab | 采样 / 拒绝采样 | `TpTopKPacket(G)` | 轻量 Top-32 候选包交换（避免全词表 AllGather） |
| 同布局或 `group_size == 1` | 同布局 | `NoOp` | 零通信核、零同步 |

---

## 5. 典型配置示例

以下示例展示同一声明式模型如何无硬编码覆盖多种消费级硬件形态：

### 5.1 双卡 RTX 3080 20GB（对应当前 Qwen4-35B Plan-B）
```json
{
  "devices": [0, 1],
  "components": {
    "embed":       { "mode": "host_uva" },
    "ple":         { "mode": "host_mmap" },
    "vision":      { "mode": "pp", "stages": [[0], [1]], "stage_layers": [14, 13] },
    "linear_attn": { "mode": "tp", "size": 2 },
    "full_attn":   { "mode": "tp", "size": 2 },
    "moe_routed":  { "mode": "ep", "size": 2 },
    "moe_shared":  { "mode": "replicated" },
    "lm_head":     { "mode": "tp", "size": 2 },
    "mtp":         { "full_attn": "tp:2", "moe_routed": "ep:2", "lm_head": "tp:2" }
  }
}
```

### 5.2 单卡 RTX 5090 32GB
所有计算组件 `size = 1`（`Single([0])`），`embed` / `ple` 视显存余量选 `gpu` 或 `host_uva/host_mmap`，全部通信子组为 `nullptr`，捕获的 CUDA Graph 中不产生任何通信节点。

### 5.3 四卡 20GB（`num_kv_heads = 2` 约束下的混合并行）
```json
{
  "devices": [0, 1, 2, 3],
  "components": {
    "embed":       { "mode": "host_uva" },
    "ple":         { "mode": "host_mmap" },
    "vision":      { "mode": "pp", "stages": [[0], [1], [2], [3]] },
    "linear_attn": { "mode": "tp", "size": 4 },
    "full_attn":   { "mode": "dp_tp", "dp": 2, "tp": 2 },
    "moe_routed":  { "mode": "ep", "size": 4 },
    "moe_shared":  { "mode": "replicated" },
    "lm_head":     { "mode": "tp", "size": 4 }
  }
}
```

### 5.4 异构显存双卡（例如 24GB + 16GB）
`vision` 配置为 `{"mode": "single", "ranks": [0]}` 或按比例切分 `stage_layers`；`moe_routed` 支持显式 `experts_per_rank`（例如 `[152, 104]`）匹配两卡可用显存上限。

---

## 6. CLI、`inspect` 与 `recipes/` 集成约定

保持低门槛默认用法与可复现声明式配置的平衡：
1. **默认零配置（Auto-Planner）**：未传入并行配置时，模型插件根据 `DeviceMesh` 自动生成最优 `ParallelPlan`，并在启动日志输出一行紧凑摘要（例如 `[EdgeNG] Parallel Plan: embed=host_uva ple=host_mmap vision=pp2(14+13) gdn=tp2 attn=tp2 moe=ep2(128+128) shared=rep lm_head=tp2`）。
2. **文件声明与 CLI 覆盖**：
   - `edgeng serve` 与 `edgeng inspect` 提供通用选项 `--parallel-plan <path.json>` 与可重复局部覆盖 `--parallel <component>=<spec>`（如 `--parallel vision=single:0 --parallel moe_routed=tp:2`）；
   - `recipes/<model>/<platform>/` 随启动脚本提供显式 `plan.json`，将硬件相关并行配置外置到 recipe，而非写死在 C++ 源码中。

---

## 7. 渐进式重构路线与性能门禁

重构分四个独立可验证阶段推进，每阶段须满足 `CTest`、`compute-sanitizer --tool memcheck` 及双卡 `bench_qwen4_e2e` 吞吐/延迟零回归：

1. **Phase A（`packages/core/` SPI）**：新增 `spi/parallel.h`（`DeviceMesh`、`CommGroup`、`ComponentSpec`、`ParallelPlan`），扩展 `ServingEngineConfig` 与 `ICommunicator` 工厂支持子集设备组；保持现有调用零破坏。
2. **Phase B（`qwen4_moe` `RankShardDesc` 解析与权重解耦）**：实现 `Qwen4ParallelPlanner::resolve()`（含 auto-planner 与校验），重构 `weight_loader.cu` 与 `vision_encoder.cu` 改为读取 `RankShardDesc` 切片区间；支持单卡、双卡、自定义 ViT `single/pp2`、`moe_routed=ep/tp` 与非对称专家切分。
3. **Phase C（`runner.cu` 边界转换解耦与性能回归门禁）**：用分组件 `CommGroup*` 和 `TransitionOp` 替换 `runner.cu` 中分散的 `world_size` 判断；通过 `bench_qwen4_e2e` 与 `nsys` 确认双卡 Plan-B 耗时与重构前一致。
4. **Phase D（CLI / `inspect` / `recipes` 接入与多卡算子扩展）**：暴露 `--parallel-plan` / `--parallel`、更新 `edgeng inspect` 消费统一计划、在 `recipes/` 中沉淀 `plan.json`；后续面向 4+ 卡或更大模型时按需增量补充 `AllToAll`（`DP-Attn -> EP-MoE`）及 LLM `PP` 阶段接力。

---

## 8. 落地验证结果（双卡 RTX 3080 20GB，Qwen4-35B-A3B-NVFP4 + DFlash2）

完成 Phase A–D 重构后，单测（`test_core` 含 `DeviceMesh` / `ParallelPlan` / `CommGroupManager`，`test_qwen4_ops` 含 `Qwen4ParallelPlanner`）、`compute-sanitizer --tool memcheck`（0 errors）以及实机 35B Whole-Step CUDA Graph（`K=7`）验证结果如下：

| 配置（`bench_qwen4_e2e --cuda-graph`） | 解析摘要 | GPU0 / GPU1 权重显存 | 单步耗时 (`ms/step`) | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| 默认 Auto / `plan.json` (`T=0.0`) | `vision=pp2(14+13) gdn=tp2 attn=tp2 moe=ep2(128+128) lm_head=tp2 dflash2=tp2` | `10.05 / 10.05 GiB`（KV 池由 `5.09` 增至 `5.47 GiB`） | `9.25 ms`（`draft=0.90, verify=8.18`） | 与重构前一致（零回归），精确 arena 估算释放约 `380 MiB/GPU` 给 KV 池 |
| 默认 Auto / `plan.json` (`T=1.0, top_p=0.95, top_k=20`) | 同上 | `10.05 / 10.05 GiB` | `9.19 ms`（`draft=0.88, verify=8.12`） | 温度无关 Whole-Step Graph 零回退 |
| 非对称异构计划 (`moe_routed=ep:152,104`, `vision=pp:20+7`) | `vision=pp2(20+7) ... moe=ep2(152+104)` | `11.64 / 8.47 GiB`（差值 `3.17 GiB`） | `9.38 ms`（`draft=0.90, verify=8.30`） | 验证异构显存按专家与 ViT 层数独立切分及零报错执行 |
| 复制词表头 + 单卡 ViT (`lm_head=replicated`, `vision=single:0`) | `vision=single:0 ... lm_head=rep` | `10.42 / 10.42 GiB` | `9.70 ms`（`draft=1.10, verify=8.43`） | 跳过 TopK 跨卡包交换，输出与默认 Plan-B 首段一致；验证 `lm_head=tp2` 更优 |
| 复制 FullAttn (`full_attn=replicated`) | `attn=rep moe=ep2(128+128)` | `10.18 / 10.18 GiB` | `9.24 ms`（`draft=0.88, verify=8.19`） | 短上下文省去 10 次 FullAttn PCIe AllReduce |

