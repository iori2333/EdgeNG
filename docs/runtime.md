# C++20 Runtime、KV Pool 预分配与 CUDA Graph 设计

本文档说明 `packages/core/` 中的模型无关 SPI、调度与执行线程模型、双阶段 GPU/Host KV Pool 预分配协议、分层 offloading 以及 `CudaGraphPool`。

---

## 1. SPI 契约

`packages/core/include/edgeng/spi/` 定义共享层与扩展层之间的接口：

- **`IServingBackend` & `ServingBackendRegistry`**（`spi/serving_engine.h`）：
  - 提供 `init(ServingEngineConfig)`、可选启动预热 `warmup()`、`acquire_slot` / `release_slot`、`prefill_slot`、可选分块 prefill 接口（`supports_chunked_prefill` / `begin_prefill_slot` / `step_prefill_slot`）、`step_batch`、`force_tokens_slot`，以及容量与水位查询接口（`effective_max_seq_len()`、`kv_pool_gpu_*()`、`kv_pool_host_*()`、`available_kv_pages()`）。
  - `ServingEngineConfig` 仅包含通用字段（设备列表、显存与主机内存预算、最大批大小、MTP/Vision/PrefixCache/CUDA Graph/Warmup 开关）；模型专有参数通过 `std::unordered_map<std::string, std::string> model_options` 传入，由具体后端解析与校验。
  - 当 `enable_warmup == true`（默认）时，`AsyncServingEngine::start()` 在 `init()` 成功后、暴露 `/health` 前调用 `backend_->warmup()`，且预热完成后须清空槽位与临时页、不向 prefix cache 或 `ServingMetrics` 写入记录。
  - 支持编译期注册和运行期 `dlopen("libedgeng_model_<type>.so")` 动态加载。
- **`IModelRunner` & `ModelFactoryRegistry`**（`spi/model_runner.h`）：定义显存估算、权重绑定与单步前向接口。
- **`ICommunicator` & `CommFactoryRegistry`**（`spi/comm.h`）：抽象多卡通信后端（如 `pcie_dual`），要求集合通信使用固定地址的设备端序列号以兼容 CUDA Graph replay；除 `all_reduce_sum` / `all_reduce_add` 外，还提供架构无关的 `all_reduce_add_rmsnorm_quant()` 四合一融合入口（不支持形状时通过 `fused_executed = false` 无损回退）以及 `all_gather_small()` 小包交换原语（统一承载 TP 词表 Top-K 候选包交换）。面向多组件异构并行（`DeviceMesh` / `CommGroup` / `ParallelPlan`）的 SPI 演进设计见 [parallelism.md](parallelism.md)。
- **L3/L4 算子编译期分发边界（独立于 `packages/core/`）**：为保持 `packages/core/` 仅承载稳定运行时契约且不因算子演进而触发 `core` / `serve` 重编，跨模型算子以“轻量 `KernelTraits` `concept` + 模块化能力基类（`LinearOpsBase` / `Nvfp4LinearOpsBase` / `Nvfp4MoeOpsBase` / `GdnOpsBase` / `PagedAttnOpsBase`）+ `override`/`final` 后端类”统一内聚于 `packages/kernels/`（`include/` + `src/{common,arch/<sm>}/`），模型专属 SM `final` 后端位于 `packages/models/<model>/src/arch/<sm>/`（见 [architecture.md](architecture.md) §2.1）。

---

## 2. 双阶段 GPU/Host KV Pool 预分配与 `max_seq_len` 推导

为避免推理热路径中的动态 `cudaMalloc` 与显存碎片，同时允许显式约束 GPU 与主机侧内存上限，后端初始化采用两阶段内存规划（two-phase memory planning）：

```text
Phase 1: 固定资源初始化与显存测量
  1. 分配权重 Arena 并加载模型权重（及可选多模态编码器）
  2. 分配与上下文长度无关的固定计算/激活工作区（fixed scratch arena）
  3. 在每张 GPU 调用 cudaMemGetInfo(&free_b, &total_b)，测得包含 CUDA context 与通信缓冲的已用显存
        |
        v
Memory Planner
  - 每卡目标显存上限:
      * 优先取逐卡预算 max_vram_bytes_per_gpu[r]
      * 其次取统一预算 max_vram_bytes
      * 均未指定时取 total_b * gpu_memory_utilization（默认 0.90）
  - 扣除运行期与 CUDA Graph 余量（启用 Graph 时 512 MiB，否则 192 MiB），并与物理 free_b 取小值
  - 跨卡取最小值作为对称的每卡 gpu_kv_budget
  - 上下文长度决策:
      * 扣除每槽固定循环/卷积状态、页表与少量 GPU 状态快照预留后，剩余显存全部作为统一物理 KV 页池（所有活跃槽位与 GPU prefix cache 共享）
      * max_seq_len == 0 (auto): 按统一物理 KV 页池容量推导最大可行 effective_max_seq_len
        （向下对齐至 256 tokens 且不超过 max_position_embeddings），单请求上下文上限不随 max_batch_size 或 prefix cache 呈比例切分
      * max_seq_len > 0 (explicit): 校验是否满足统一物理 KV 页池预算；超限时 fail-fast，返回最大支持长度与所需显存
  - 主机侧 KV Pool 预算（host_kv_cache_bytes）:
      * 0: 禁用 Tier-2 主机内存 KV 池
      * >0: 读取 /proc/meminfo MemAvailable，确认保留 >= 2 GiB OS 余量后按指定大小预分配 pinned host memory
      * -1 (auto): 扣除模型自身主机常驻表与 OS 安全余量后计算默认上限
        |
        v
Phase 2: 静态池预分配
  1. 在每张 GPU 预分配统一物理 KV 页池（全槽位与 prefix cache 共享）、每槽独立循环状态与页表，以及小规模 GPU 状态快照池
  2. 在主机内存预分配 Tier-2 pinned host KV pool（冷状态快照与溢出 KV 页）
  3. 回填 effective_max_seq_len 及 GPU/Host KV Pool 指标至 ServingMetrics
```

运行期约束：
- `AsyncServingEngine` 在请求入队时按 `effective_max_seq_len` 校验 prompt 长度并裁剪 `max_tokens`；存在活跃请求时通过 `available_kv_pages()` 执行页级准入背压（page-level admission backpressure），避免并发总长度超出统一物理页池容量。
- `ServingMetrics` 通过 `/metrics` 暴露 `effective_max_seq_len`、`max_batch_size`、`kv_pool_gpu_bytes/pages/tokens` 与 `kv_pool_host_bytes/entries/pages`。

---

## 3. 统一物理 KV 页池与分层 Offloading

`packages/core/include/edgeng/memory/state_pool.h` 与模型后端协同维护统一物理页池与两层状态存储：

```text
Tier 1 (Unified GPU Physical Paged KV Pool + Hot Recurrent Snapshots):
  - 所有活跃槽位（0 .. max_batch_size-1）与 GPU prefix cache 共享同一块物理 16-token KV 页池
  - 每个槽位持有固定地址的设备端页表 d_page_table（兼容 CUDA Graph）
  - 完整满页（full page）按 16-token 链式哈希（含多模态 image_hash 签名）原地索引并引用计数（active_ref），保存与 GPU 命中均为零拷贝（zero D2D copy）
  - 未被活跃请求引用的缓存页（active_ref == 0）滞留显存并进入 LRU 淘汰队列；活跃请求需要物理页时自动回收或溢出至 Tier 2
  - 断点快照池：保存混合架构中无法按页拼接的循环/卷积状态与 1 个边界尾页（恢复时分配私有 COW 页）
        ▲  (异步双流 Copy Engine DMA / SM-UVA 零中转，热路径无动态分配)
        ▼
Tier 2 (Pinned Host RAM KV Pool):
  - 启动期按 --host-kv-cache-size 预分配的 mapped pinned host memory（cudaHostAllocMapped，支持 UVA 访问）
  - 独立低优先级 d2h_stream 后台主动写回（proactive write-back）完整满页与 GDN 快照，使后续显存淘汰降级为 O(1) 零拷贝回收
  - 独立高优先级 h2d_stream 按前向层序（Meta -> GDN 三元组 -> FullAttn KV）异步预取，通过每层 cudaEvent 与计算流重叠
```

---

## 4. 调度与并发执行模型

### 4.1 线程与异步事件通道
- **1-Master + N-Worker**：
  - `AsyncServingEngine` 运行独立后台线程，处理请求入队校验、槽位分配（`acquire_slot` / `release_slot`）、prefill、continuous batching decode 以及客户端取消（`cancel`）。
  - `WorkerGroup` 为每张 GPU 维护 1 个常驻线程与非阻塞 `cudaStream_t`，采用 Dekker 原子短时自旋后回退条件变量（hybrid spin-before-sleep）同步，活跃解码期消除 OS futex 唤醒抖动，空闲期 CPU 占用回落至 0%。
  - 后台线程向事件队列写入 `TokenEvent` 后通过 Linux `eventfd` 唤醒 Rust Tokio（`AsyncFd<OwnedFd>`）事件循环，前后端零 Python 运行时、零 GIL 与零轮询开销。

### 4.2 Continuous Batching、分块 Prefill 穿插与自适应 MTP
- **Continuous Batching（`B = 1 .. max_batch_size`）**：调度器将就绪槽位合并传入 `IServingBackend::step_batch()`，在批维共享稠密线性层、MoE、卡间 all-reduce 与 LM head 的权重读取。
- **分块 Prefill 穿插（Chunked-Prefill Interleaving）**：当后端实现 `supports_chunked_prefill()` 且存在活跃 decode 槽位时，调度器在每轮循环中仅推进 1 个 prefill chunk（`<= 512` tokens）即穿插执行一次活跃槽位的 `step_batch()`，将并发长冷启动对在途流式输出的尾延迟（ITL）限制在单个 chunk 耗时内；无活跃 decode 槽位时连续推进所有 chunk，并在每个 chunk 边界检查 `cancel()` 以支持快速中止。
- **自适应推测深度 $K(B)$**：随并发批大小 $B$ 调整每请求 draft 步数，在单流低 TPOT 与多并发聚合吞吐之间做折中。
- **`thinking_budget` 上限控制**：当请求指定 `thinking_budget > 0` 且 thinking block 生成 token 数到达上限时，调度器调用 `force_tokens_slot()` 强制注入闭合标签（如 `</think>`）。
- **`MtpController`**：基于滑动窗口接受率与标定延迟表调整目标 $K$，支持设备端置信度早停。

---

## 5. `CudaGraphPool`

`packages/core/include/edgeng/runtime/graph_pool.h` 按 `(StepKind, batch_size, num_tokens, variant_id)` 缓存并复放 CUDA Graph：

- **Whole-Step Single CUDA Graph**：支持将完整 decode / MTP verify 步骤（前向、卡间通信、采样、状态提交）捕获为单张 Graph，降低 kernel launch 开销与主机同步频次。
- **设备端长度与分桶网格**：对依赖当前序列长度的注意力/索引算子，通过设备端 `d_kv_lens` 与对数分桶编码（`variant_id`）维持静态图网格，覆盖 `4K..1M` 上下文区间。
- **CUDA 13.5 `WHILE` Conditional Graph**：提供 `cudaGraphCondTypeWhile` 封装，支持将 MTP 自回归 draft 循环及早停条件置于设备端执行。
