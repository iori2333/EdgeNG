# SM86 算子实测与 Roofline 分析

2026-12-20，基线 `42244ab`。在单张 RTX 3080 20 GB 上，主要收益来自 Router 减少权重重复读取、Top-32 消除局部内存访问、GDN 验证阶段并行化时间步。INT8 LMHead 已接近显存带宽上限，减少指令对其延迟影响很小。

第二轮采用可选工作区并行选择 Top-32，并改写了 Router 预填充、mHC 投影和 GDN 验证路径。[最终数据与接入方法](#第二轮算法改写与布局实验)列在文末。

## 第一轮测量口径

- CUDA 13.5.79，驱动 620.70.10，Nsight Compute 2026.4.1，Nsight Systems 2026.5.2，Release 预设 `p0-sm86`。GPU 0，68 SM，5 MiB L2，未锁频。
- 用同一份新版 benchmark 分别加载旧、新动态库，轮换先后顺序并丢弃首轮。下表为各进程 CUDA Event 均值的中位数，Router、Top-32、GDN 各 8 轮，Linear 和 RMSNorm 各 5 轮。数值为 µs，加速比按未舍入的中位数计算。
- Router 和 Top-32 使用固定种子的随机输入，10 次预热后连续执行 100 次，缓存可复用。GDN 用 30 层不同的状态构建 CUDA Graph，表中为每层耗时。INT8 GEMV 在每次回放前清空 32 MiB 缓冲区以驱逐 L2 数据。RMSNorm 单独计时，包含 launch 开销。
- Nsight Systems 用于区分 kernel 时间与间隔，Nsight Compute 用于核对访存、指令及占用率。两者的独立采样有频率、重放和缓存差异，表中加速比只取未挂 profiler 的 Event 数据。TP2、EP2 代表单卡上的分片形状，未计入双卡传输、模型其他层和服务端开销。

| 路径 | 形状 | 基线 µs | 优化后 µs | 加速 |
|---|---|---:|---:|---:|
| Router + Top-8 + EP2 | T=1 | 10.70 | 6.28 | 1.70× |
| Router + Top-8 + EP2 | T=6 | 15.06 | 6.80 | 2.21× |
| Router + Top-8 + EP2 | T=512 | 140.79 | 31.81 | 4.43× |
| TP2 Top-32 + LSE | T=1, V=16384 | 35.06 | 9.72 | 3.61× |
| TP2 Top-32 + LSE | T=6, V=124160 | 78.00 | 20.05 | 3.89× |
| GDN Decode | T=1 | 7.46 | 7.49 | 1.00× |
| GDN Verify | T=6 | 10.78 | 8.52 | 1.27× |
| GDN Verify | T=8 | 12.10 | 8.97 | 1.35× |
| GDN Commit | T=4 | 4.36 | 4.36 | 1.00× |
| GDN Prefill | T=512 | 218.00 | 210.14 | 1.04× |
| INT8 GDN QKVZAB | M=6, N=6176, K=2048 | 26.10 | 24.81 | 1.05× |
| INT8 Attention QKV | M=6, N=4608, K=2048 | 21.57 | 19.88 | 1.09× |
| INT8 mHC Down Split-K | M=6, N=256, K=8192 | 10.75 | 9.24 | 1.16× |
| INT8 LMHead | M=6, N=124160, K=2048 | 368.13 | 366.61 | 1.00× |
| RMSNorm + Residual + INT8 | M=512, H=2048 | 8.99 | 7.62 | 1.18× |
| RMSNorm + Residual + INT8 | M=6, H=8192 | 6.65 | 5.79 | 1.15× |
| RMSNorm + Residual + INT8 | M=512, H=8192 | 54.12 | 52.73 | 1.03× |

## 从静态读写量到硬件计数器

CUDA 设备属性给出 320 bit 总线、9501 MHz 显存时钟和 1710 MHz 标称 SM 时钟。理论显存带宽为 `2 × 9501 MHz × 320 / 8 = 760.08 GB/s`。按每次 FMA 两次运算计，标称 FP32 和 BF16 Tensor Core FP32 累加峰值分别约 29.8 和 59.5 TFLOP/s。对应转折点约 39 和 78 FLOP/B。单次冷启动的理想下界取 `max(必要字节数 / 带宽, 有效运算数 / 对应计算峰值)`。实际还受 L2、并行度、同步和指令依赖限制。项目基准中的 721.8 GB/s 是只读实测参考，和这里的理论带宽及 ncu 按运行时频率给出的百分比口径不同。

### Router

H=2048、E=256、T=512 需要 0.537 GFLOP。输入和权重共 3 MiB，假定每项只读一次且只写 Top-8，约 169 FLOP/B。标称 FP32 计算下界约 18.0 µs，BF16 Tensor Core 约 9.0 µs，显存下界约 4.2 µs。旧实现每个 token 单独扫描 1 MiB 权重，L2 上的算术强度远低于上述理想值。

- ncu 的 `lts__t_bytes.sum` 从 248.31 MB 降至 35.86 MB，L2 吞吐从 83.08% 降至 48.62%，DRAM 从 4.53% 变为 14.97%。每个 CTA 复用权重计算 16 个 token，每个 warp 用 128 bit 加载和两组 BF16 MMA，FP32 累加。64 个 CTA 每块 8 个 token 的中间版本仍有 70.22 MB L2 流量。
- nsys 中 T=512 的投影与 Top-8 合并 kernel 中位数从 146.82 降至 24.93 µs，EP2 排列从 9.73 降至 6.08 µs，间隔约 0.70 µs。仍只有 32 个 CTA，进一步拆块要权衡权重复用和 SM 覆盖率。
- T=6 只需读取约 1.07 MB 输入和权重，冷读下界约 1.41 µs。改用 CTA 内 Split-K 后，ncu 的投影指令数从 444672 降至 46592。T<4 保留按行 GEMV。Top-8 对 logits 做整数序键归约，重归一化时只计算胜出项的指数。两条路径共用 warp 前缀和与专家编号破平规则。

### TP2 本地 Top-32

T=6、V=124160 的 BF16 输入约 1.49 MB，冷读一次的下界约 1.96 µs。比较、置换和指数运算占比高，单独用 FP32 FLOP/s 不足以判断瓶颈。

原实现每线程保留四项，32 个高分落在同一线程时可漏选。现在先从每线程最大值求第 32 名的保守下界，再在累加全词表 LSE 时检查所有可能入选的元素。通过 warp 位掩码跳过空列，局部双调排序和树形归并保留完整 Top-32。并列分数优先较小的本地索引，再做词表映射。对齐的完整 warp 向量走模板特化，尾部和非对齐行有标量回退。

ncu 的局部内存读写分别从 121070 和 124253 个 sector 降为 0，L2 流量从 7.28 降至 3.39 MB。活跃 SM 上的占用率从 13.49% 提升到 65.61%，但每个 token 仍只有一个 CTA，6 个 CTA 只能同时占用至多 6 个 SM。nsys 中此形状的 kernel 中位数从 87.36 降至 19.55 µs。第二轮进一步评估了多 CTA 分片与二次归并。

### GDN

只读 T=6 的卷积、归一化和门控至少需约 0.205 MB 数据，理想显存时间约 0.27 µs。原网格只有 32 个 CTA，各自串行执行 6 步。拆分为 32×6 后，ncu 的 DRAM 读取量约 114 KB，L2 流量从 304 增至 615 KB，实际占用率从 7.02% 提升到 19.45%。nsys 上卷积 kernel 中位数从 4.58 降到 1.82 µs。长序列每块处理 4 步，短序列写回历史时保持单块内有序更新。

只读递推每层读取 1 MiB FP32 状态，另有 Q/K/V、门控及输出。仅状态冷读至少 1.38 µs。每行从 8 个线程增加到 16 个线程的实验没有稳定收益，保留原分组。只提交状态时编译掉 Q 的读取。GDN 表中的每层耗时包含实际执行的各阶段，不能用状态字节数直接推断 DRAM 利用率。

### INT8 Linear 与 RMSNorm

- M=6 的 DP4A GEMV 复用权重后约 12 OP/B。完整 LMHead 的 254.28 MB 权重单独冷读至少 334.54 µs，实测有效权重带宽约 694 GB/s。ncu 的 DRAM 吞吐为 93.32%，即使 warp 指令从 4445 万降至 2943 万，时间仍基本持平。N=6176 时 K=2048 特化及 REDUX 归约把 DRAM 吞吐从 72.94% 提高到 78.88%，指令从 221 万降至 146 万。Split-K 内部分界向下对齐到完整 warp 步长，最后一片覆盖尾部。
- 对 `z = (x + residual) × (gamma + offset)`，正的逆 RMS 在逐行 INT8 量化倍率中抵消。一起归约平方和与 `max(abs(z))`，把逆 RMS 保留在输出 scale 和近零判定中。H=2048 使用寄存器，通用路径由三遍扫描降至两遍。M=512 时 nsys 的 H=2048 kernel 从 7.01 降至 5.82 µs，H=8192 从 51.97 降至 50.66 µs，后者在 ncu 中达到 86.28% DRAM 吞吐。热缓存 Event 时间不适合与冷读下界直接比较。
- 对照项 mHC PreMix 在 T=512 时已达 88.31% DRAM 吞吐。此次未改动 mHC 混合、稀疏注意力和 NVFP4 专家计算。

## 第一轮正确性与复现

全套 6 个 CTest 通过。三个改动涉及的测试均通过 Compute Sanitizer 的 memcheck、racecheck、synccheck。旧版能复现 Top-32 ID 错误、K=4160 时 Split-K 未写满临时区，以及 GDN 卷积和 RMSNorm 的共享内存竞争。新测试覆盖每个专家的 token 与权重、完整 Top-32 数据包、LSE、非对齐行、零输入和量化尺度。INT8 Linear 对量化参考的最大 BF16 误差为 0，RMSNorm 最低余弦相似度为 0.999786，GDN INT8 最低为 0.999706。未测完整模型的生成质量或端到端 tokens/s。

```bash
cmake --preset p0-sm86
cmake --build --preset p0-sm86 -j6
ctest --test-dir build/p0-sm86 --output-on-failure
export CUDA_VISIBLE_DEVICES=0
B=build/p0-sm86/packages/kernels/sm86
for op in mhc_router_sample gdn int8_linear; do
  "$B/bench_$op"
  nsys profile --cuda-graph-trace=node -t cuda --sample=none --cpuctxsw=none \
    -o "build/$op" "$B/bench_$op"
  nsys stats -r cuda_gpu_kern_sum "build/$op.nsys-rep"
  for tool in memcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 2 "$B/test_$op"
  done
done
ncu --clock-control none -k regex:tp2_local_topk -s 112 -c 1 \
  --section SpeedOfLight --section SpeedOfLight_RooflineChart \
  --section Occupancy --section WarpStateStats --section LaunchStats \
  --metrics lts__t_bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum \
  -o build/topk "$B/bench_mhc_router_sample"
```

按当前 benchmark 顺序，`-s` 只计匹配的 launch。Router 预填充取 `moe_router_mma_top`（旧版 `moe_router_fp32`）跳过 2 次，T=6 取 `moe_router_small_t` 跳过 112 次。GDN 取 `gdn_conv_l2norm` 跳过 1052 次。INT8 取 `int8_gemv_dp4a_kernel` 跳过 72 或 372 次，分别为 GDN 投影和完整 LMHead。两个 RMSNorm kernel 各跳过 132 次。核对报告中的网格、模板参数及输入形状后再比较。对照基线时先单独构建旧库，再用 `LD_LIBRARY_PATH` 让同一组新 benchmark 加载旧库。

## 第二轮算法改写与布局实验

这一轮以上表优化后的动态库为对照，重新轮换测量两版实现。下表单位为 µs。短序列 Router、GDN 和 mHC 自动分发，Top-32 需显式传入工作区。两个版本的 Router 与 Top-32 驱动使用相同的随机输入与分配顺序，新驱动额外测量分块路径。GPU 未锁频，跨轮的绝对数值会变动。

| 单卡分片路径 | 形状 | 第一轮复测 | 第二轮 | 加速 |
|---|---|---:|---:|---:|
| TP2 Top-32 + LSE | T=6, V=124160 | 19.880 | 9.325 | 2.13× |
| TP2 Top-32 + LSE | T=1, V=16384 | 9.650 | 6.975 | 1.38× |
| Router + Top-8 + EP2 | T=512 | 31.570 | 25.500 | 1.24× |
| Router + Top-8 + EP2 | T=6 | 6.625 | 6.630 | 1.00× |
| Router + Top-8 + EP2 | T=1 | 6.180 | 6.180 | 1.00× |
| INT8 mHC Down | M=6, N=256, K=8192 | 9.26 | 7.71 | 1.20× |
| INT8 mHC Up | M=6, N=8192, K=256 | 8.30 | 7.81 | 1.06× |
| GDN Decode | T=1 | 7.47 | 7.34 | 1.02× |
| GDN Verify | T=6 | 8.46 | 8.24 | 1.03× |
| GDN Verify | T=8 | 8.91 | 8.67 | 1.03× |
| GDN Commit | T=4 | 4.34 | 4.34 | 1.00× |

### Top-32 与 LSE

每 4096 个 BF16 值分给一个 CTA。每线程取连续 8 项，用最大值和起始索引为向量排序。未入选的向量前面至少有 32 个不同元素，即使分数相同也能按本地索引确定先后。因此只需在胜出的 32 个向量内重新选出 32 项。块内用 BF16 的 16 位有序表示和 16 位局部索引组成键。跨块归并用块号与块内名次破平，最后查回完整索引，再执行词表映射。每块独立产生最大值及平移后的指数和，归并时按全局最大值重新缩放，保留全词表 LSE。

调用方预分配设备数组 `LocalTopKWorkspace[max_tokens]`，在 `launch_tp2_local_topk` 的 stream 参数前传入。每 token 4352 B，T=6 合计 25.5 KiB，同一 stream 可复用。适用范围为 16384 ≤ V ≤ 131072，1 ≤ T ≤ 65535。旧接口、空工作区和超出范围的形状继续使用单 CTA 路径，输出包仍为 264 B。没有热路径分配或跨 CTA 自旋。

T=6 时主阶段从 6 个 CTA 扩大到 186 个，ncu 的每 SM 波数从 0.09 升到 0.91，DRAM 吞吐从 10.08% 升到 26.62%。两阶段合计约 1.80 MB L2 流量。nsys 的分块和归并中位数分别为 6.82 和 2.88 µs。ncu 显示每条发射指令平均分别有 8.2 和 9.9 个周期等待 CTA 屏障。归并仍只有 6 个 CTA。1.96 µs 是 BF16 输入的单次冷读时间，无法覆盖块内排序、跨块归并、LSE 和两次启动。

### Router 与 EP2

预填充仍用 16 个 token 复用一份权重分块。按 CTA 编号异或 K 块号，两个输入使用相同的遍历次序，累加保持 FP32。短序列 Split-K 和预填充分开设置展开因子。EP2 对至多 4096 个候选保留首次直方图原子加返回的位置，扫描后直接按专家写入 32 KiB 共享内存，再合并写回全局内存。更大批次沿用两遍扫描。

T=512 的 nsys 投影与 Top-8 从 28.51 降至 24.93 µs，EP2 从 6.94 降至 3.58 µs。ncu 的 EP2 L2 流量从 187.97 降至 126.85 KB。投影仍需约 36 MB L2 流量，每 SM 0.24 波，平均 15.3 个周期等待 L1TEX 数据。单次 ncu 冷缓存重放中投影耗时反而从 34.37 增至 38.05 µs，连续调用的收益以 Event 和 nsys 为准。全路径 25.50 µs 是矩阵乘法标称计算下界 9.0 µs 的 2.83 倍。

T=6 时统一展开因子曾导致约 0.12 µs 回退，恢复 Split-K 路径的展开因子 8 后，投影 SASS 与基线一致，nsys 都为 3.296 µs。ncu 测得每 SM 仅 0.12 波。要继续缩短 6.63 µs 的全路径，需要同时考虑投影与单 CTA 的选择和排列阶段。

### mHC 投影与 GDN

- Down 每个输出行用 512 个线程，每线程读取 16 B 权重，先用 DP4A 和 warp REDUX 累加，再在 CTA 内归约 16 组 INT32 部分和。原来的 8 路 Split-K 需要 48 KiB 全局临时区和一次独立归约。nsys 中两段分别为 6.69 和 1.44 µs，新 kernel 为 6.72 µs。ncu 记录的新 kernel DRAM 吞吐为 44.21%，收益来自去掉第二次启动和中间结果。
- Up 以 16 个输出通道和至多 8 个 token 为一个 warp 的计算块，对两个操作数执行相同的 K 维置换。行主序向量加载直接供给 INT8 MMA。ncu 的 warp 指令从 892928 降至 64512，DRAM 吞吐从 44.68% 升至 54.93%。两次投影各冷读 2 MiB 权重，合计理论下界 5.52 µs，实测 15.52 µs 是两个独立 Graph 计时的和。Up 和 Down 每条发射指令平均分别等待约 44 和 40 个周期的 L1TEX 数据，实际耗时还包含启动、激活读取和输出写回。
- GDN 只对固定 T=6、8 的只读验证编译特化，动态步数仍支持设备端提交。门控量化对非负绝对值用无符号 REDUX，消除一次 CTA 同步。T=6 时 nsys 的递推从 5.54 降到 5.47 µs，门控归一化从 1.95 降到 1.82 µs。ncu 递推的 DRAM 吞吐为 23.83%，每 SM 仅 0.38 波，每步依赖前一步更新后的 FP32 状态。1.38 µs 仅覆盖每层状态冷读。尝试让每行 16 或 32 个线程直接读取 Q/K，未能在两个窗口上稳定提速。

### 未采用的布局与验证范围

用随机权重直接模拟预排后的访存，分别测试 INT8 的 16×64 和 BF16 的 16×32 分块。该实验只筛选读取性能，没有计入转换时间。INT8 GDN 投影的单 warp MMA 从约 33.6 降至 26.5 µs，继续在 CTA 内拆分 K 仍需约 25–26 µs，未超过行主序 DP4A 的 24.7 µs。Router 分块读在同场测试中从约 37 增至 42 µs。最终沿用原始行主序，没有预排耗时或额外权重副本。

全套 6 项 CTest 和三组算子的 memcheck、racecheck、synccheck 均通过。Top-32 对照 CPU 部分排序得到的前 32 项和双精度 LSE，覆盖并列、负无穷整块、非对齐尾块、索引映射、超范围回退，以及 CUDA Graph 内复用工作区后接 MTP 采样。Router 逐专家验证两个 EP 分片和 512/513 边界。mHC 投影相对 FP32 参考最低余弦相似度 0.999906，相对量化 BF16 参考的最大绝对误差约 0.00003。未测双卡通信、完整模型吞吐或生成质量。

原始报告位于本机 `build/sm86-profiles-round2/`。沿用前文 ncu 选项，分别对 `tp2_topk_tiles` 和 `tp2_topk_merge` 跳过 112 次匹配，`moe_router_mma_topk8`、`moe_ep2_filter_permute` 和 `moe_router_small_t_mma` 各跳过 2 次，`int8_gemv_longk` 和 `int8_gemv_mma_shortk` 各跳过 12 次，`gdn_recurrence_kernel` 和 `gdn_rmsnorm_gated_quant` 各跳过 1052 次。对照旧库时使用增加工作区重载前的 Router 基准程序。

## 第三轮融合与 Tensor Core 递推改写

在第二轮基础上进一步落地三项关键优化（全部通过 6 项 CTest 及 `memcheck / racecheck / synccheck` 零错误检验，`ncu` 实测全部新核 0 local spill / 0 SMEM bank conflict）：

| 路径 | 形状 | 第二轮 µs | 第三轮 µs | 加速 | 关键改写与 `ncu` 指标 |
|---|---|---:|---:|---:|---|
| GDN Verify (RO) | 30L, T=6 | 8.24/L | **7.30/L** | 1.13× | `gdn_verify_kernel<6,32>` 单遍 BF16 `mma.m16n8k16` 投影 `[K,Q]@S^T` 与 `[K,Q]@K^T` + 寄存器无除递推（`5.15 us`, `32.1%` DRAM, 0 spill/conflict） |
| GDN Verify (RO) | 30L, T=8 | 8.67/L | **7.50/L** | 1.16× | `gdn_verify_kernel<8,32>` 同上 |
| mHC INT8 PreMix | M=1 / M=6 / M=8 | 22.20 / 22.47 / 23.17 (拆分) | **15.25 / 15.69 / 17.04** | **1.36–1.46×** | `launch_mhc_int8_pre_mix`：`mhc_norm_quant_inject` (`3.94 us`) + `int8_gemv_longk` + 融合 SMEM 量化/INT8 MMA Up/残差加/stream0 拷贝的 `int8_gemv_mma_shortk<true>` (`6.40 us`, `46.3%` DRAM) |
| Router Fused Top-8 + EP2 | T ≤ 16 | 2 遍写/散射 | **单遍直接散射** | — | `moe_softmax_top8_ep2_permute_fused_kernel` 保留首遍直方图槽位，消除二次全局扫描 |

## 第四轮：跨子层 mHC 融合、GDN Chunk-32 重构与 TC Indexer Shared Sparse Verify

基于第三轮 `ncu` 诊断结果，针对剩余高 ROI 瓶颈完成第四轮优化（全部通过 6 项 CTest 及 `memcheck / racecheck / synccheck` 9/9 零错误/零 hazard 检验，并修复了 `int8_kv_flash_decode_combine_multi_sm_kernel` 中全 CTA `__threadfence()` 与 `combine_sync` 复位竞态）：

| 路径 | 形状 | 优化前 µs | 第四轮 µs | 加速 | 关键改写与 `ncu` 指标 |
|---|---|---:|---:|---:|---|
| GDN Chunk-32 Prefill (30L) | T=512 | 6870 (229.0/L) | **3349 (111.65/L)** | **2.05×** | `wy_prep` 4-warp 分治 32×32 下三角求逆 + `float4` V 加载 + 单遍 128 列 `ldmatrix.x4`（`63.36 -> 30.34 us`, barrier stall `33.3% -> 7.9%`, 0 spill）；`state_gemm` `kVB=32` 64 块满波 + 寄存器常驻 FP32 `S[32,128]` + `cp.async.cg` 双缓冲 + 寄存器预取 `q/k` + XOR `ldmatrix.x4`（`127.81 -> 44.80 us`, `2.85×`, `long_scoreboard` `54.9% -> 8.7%`, bank conflicts `-9.3×`, 0 spill） |
| mHC 跨子层 Post+PreMix | M=1 / M=6 / M=8 | 18.36 / 18.43 / 19.77 | **15.95 / 16.26 / 17.51** | **1.13–1.15×** | `launch_mhc_post_inject_and_pre_mix` 融合 `PostInject(i)` 与 `NormQuantInject(i+1)`（ping-pong 5-CTA 与 in-place 单 CTA），单步 80 子层省去 80 次 `x_hc` 往返与 80 个 Graph 节点（与拆分版逐比特误差 `0.00`）；同时补齐 `M > 8` Prefill 路径（`M=512: 217.3 -> 206.3 us`） |
| Sparse Verify 128K (10L, Per-Token) | T=6 | 551.6 (同频) | **408.1** | **1.35×** | 新增 `indexer_score_tc_kernel`（`mma.m16n8k32.s32.s8` + `cp.async.cg` + 2 次 shuffle 4-head 归约），打破标量 `__dp4a` 算力墙（`29.0 -> 15.3 us/L`, 0 spill） |
| Sparse Verify 128K (10L, Shared Union) | T=6 | 551.6 (同频) | **350.5 (~312 boost)** | **1.57×** | `shared_across_tokens` Indexer 联合选块 + `int8_kv_flash_decode_tc_split_kernel<true, false, kMTiles>` 跨 6 个 Verify Token 单次加载 512 个稀疏 KV 块（保留逐 Token 精确因果掩码，128K 下 6 Token 仅 1.27× 单 Token Decode） |

---

## 7. Phase 2 真实权重端到端双卡实测（`Qwen4-35B-A3B-NVFP4` @ `2 × RTX 3080 20GB`）

在真实模型 `/data/models/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4`（40 层混合 30×GDN + 10×QSA FullAttn + Layer 1 20.48GB Host PLE + 256×NVFP4 路由专家 + 1 层 MTP）上，采用 Plan B（TP2 GDN/Attn/LMHead + EP2 Routed Experts + 零显存 Host PLE/Embed + `host_mapped_shm` 双卡无 NCCL 通信）实测结果如下：

### 7.1 显存与加载

- **每卡显存占用**：`10.33 GiB` 权重（9.06 GB NVFP4 专家 + 1.15 GB W8A8 非专家/MTP/LMHead + 0.13 GB INT4-G64 Draft LMHead）+ `0.41 GiB` Scratch/32K INT8 KV Cache = **`10.74 GiB / 19.60 GiB`**（每卡仍余 `~8.86 GiB` 显存，可扩展至 512K+ 上下文）。
- **热缓存双卡加载 + 重排时间**：`3.89 s`（纯加载）。

### 7.2 端到端实测吞吐与 `nsys` 瓶颈迭代

| 阶段 / 配置 | 指标 / 单步耗时 | 吞吐（tok/s） | 关键优化与观测 |
| --- | --- | --- | --- |
| 初版（未 prefault + Eager） | K=0 `16.34 ms`，K=5 `49.94 ms` | `61.2` / `56.1` | `nsys` 暴露三大瓶颈：① 20.48GB Host PLE 未预热产生 `~35 ms` NVMe 缺页；② 1,289 次 Eager 启动产生 `8.9 ms` CPU gap；③ MTP W8A8 MoE 仅 4 CTA 占用 68 SM 耗时 `108 us` |
| + Host PLE Prefault + 64-CTA MTP MoE + GDN 三联 CUDA Graph | K=0 `6.11 ms`，K=3 `9.72 ms` | `163.8` / `270.9` | GPU Active 占比达 98.6%；MTP 位置 0 实测接收率 `80–97%`；`FP32-GDN Verify` 仅比 `BF16-GDN` 慢 `0.10 ms` 且接收率略高（`36.1%` vs `34.5%`） |
| **+ INT4-G64 Draft LMHead (`cos=0.9975`) + 全量 MoE/MTP/Verify 尾段 CUDA Graph** | **K=0 `5.83 ms`** | **`171.5 tok/s`** | 无 MTP 单卡等价 ~86 tok/s，99.3% GPU 利用率 |
| **MTP K=3 推理（`<think>`，128 tok）** | **`8.99 ms/step`** (`draft=1.52, ple=0.02, verify=7.14, catchup=0.31`) | **`303.0 tok/s`** | `mean_tok/step=2.72`，`pos_acc%=[91, 53, 28]` |
| **MTP K=3 C++20 代码生成（258 tok）** | **`9.66 ms/step`**（含 0.56ms 冷页；暖页 `9.12 ms`） | **`303.6 tok/s`**（暖页 `321`） | `mean_tok/step=2.93`，`pos_acc%=[98, 67, 28]` |
| **Prefill 2048（暖页）** | **`360.9 ms`** | **`5,675.0 tok/s`** | Chunk-32 WY GDN + INT8 TC FA2 Prefill |
| **长上下文 Sparse Decode（`P=4096` / `8192`，Top-512 激活）** | `verify=7.16 ms` (`4K`) / `7.39 ms` (`8K`) | **`350.2`** (`4K`) / **`230.0`** (`8K`) | 跨越 2048 稀疏阈值后单步 Verify 延迟几乎恒定（仅 `+0.25 ms`），并修复了非 4 倍数块数下 `indexer_score_kernel` 的 warp-shuffle 死锁与非 16B 对齐 `float4` 访存 Bug |

---

## 8. Phase 3 多模态 27L ViT、nanobind + eventfd 引擎与多协议实机服务验证

在完整接入 27 层纯 CUDA/cuBLAS `Qwen4VisionEncoder`（3D MRoPE + 48×48 双线性 `pos_embed` + 2D Axial RoPE + Tiled Bidirectional FlashAttention + 2×2 PatchMerger + 64-bit hash LRU）、`packages/core` 模型无关 `AsyncServingEngine`（Linux `eventfd`）、`packages/serve` `nanobind` 扩展（`_edgeng_ext`，仅链接 `libedgeng_core.so`，动态 `dlopen` 加载 `libedgeng_model_qwen4_moe.so`）以及 FastAPI 三协议服务端后，在双卡 RTX 3080 20GB 实机验证结果如下：

- **显存占用**：GPU 0 `11.98 GB`（`11.09 GB` LLM + `0.89 GB` 27L ViT BF16 权重），GPU 1 `11.09 GB`（每卡剩余约 `7.6–8.5 GB` 显存）；启动后通过 `advise_dontneed_except({"ple_embedding", "embed_tokens"})` 仅释放 GPU 权重分片缓存并保留 21.5 GB Host PLE 分片常驻内存。
- **单测与内存检测**：
  - `Qwen4VisionEncoder` 对 FP32 参考实现 `cos = 0.999986`，`compute-sanitizer --tool memcheck` 0 errors；
  - CTest 7/7 全部通过（含 `AsyncServingEngine` `eventfd` + `thinking_budget` 单测）；
  - Pytest 4/4 全部通过（anti-injection `EncodeSegment`、字节级 UTF-8 多字节流式防乱码、实时 XML `<tool_call>` -> JSON 增量状态机、三协议 HTTP 适配器）。
- **双卡实机 HTTP 端到端验证（`MTP K=3`）**：
  - **全流程平均 Decode 吞吐**：**`308.02 tok/s`**（7 个真实请求合计生成 420 tokens，MTP 实测接收率 **`60.7%`** `272 / 448`）。
  - **Anthropic `/v1/messages`（Claude Code 协议）**：流式 SSE 在 `0.21 s` 内完成 `message_start -> ping -> tool_use (Read CMakeLists.txt) -> input_json_delta -> message_delta(stop_reason="tool_use") -> message_stop`，多轮 `tool_result` 正确闭环回答 `edgeng` 项目信息；`thinking_budget=24` 硬截断由 C++ 引擎强制注入 `</think>` 后无缝继续输出正文。
  - **真实多模态视觉端到端**：输入 `384×256` Base64 PNG 测试图（红圆、蓝方、`EDGENG 3080` 文字），经 27 层 ViT + 3D MRoPE + 双卡 NVFP4 推理总耗时仅 **`0.49 s`**（141 prompt tokens + 102 output tokens），精准识别红圆、蓝方与 `EDGENG 3080` OCR 文字。
  - **OpenAI `/v1/chat/completions` 与 `/v1/responses`**：流式 SSE、`reasoning_content`、`tool_calls` 及 `previous_response_id` 多轮记忆链全部实机通过。

---

## 9. Phase 4 双层前缀缓存（Prefix Cache）与低并发（`C = 1..4`）端到端实测及瓶颈分析

围绕单用户 / Claude Code 等真实低并发场景（`C = 1, 2, 4`），优先落地了面向 Qwen4 混合状态（10L Main + 1L MTP INT8 KV、Sparse Indexer `k_comp/k_raw_ring/k_pos_ring`、30L GDN 递推与卷积状态、Layer 1 PLE 卷积与 host `ple_ctx`、`last_hc`、3D MRoPE 偏移及多模态图像哈希隔离）的双层前缀缓存，并基于 `bench_e2e_low_concurrency.py` 与 `nsys` 完整剖析和优化了 `C = 1..4` 端到端瓶颈。

### 9.1 GPU + Pinned Host RAM 双层 Prefix Cache

- **显存与架构**：
  - **Tier-1 GPU 16-token 分页去重 KV 池**：每卡 4,096 页（`65,536` 去重前缀 tokens，`~380 MiB / GPU`），基于引用计数与含多模态图像签名的 64-bit 链式前缀哈希跨请求去重。
  - **Tier-1 GPU 循环状态快照池 + Tier-2 Pinned Host RAM LRU 降级池**：16 槽 GPU 快照（`~31.1 MiB / 槽 = ~498 MiB / GPU`，含 30L GDN 状态/卷积 + PLE 卷积 + `last_hc` + `<=2` 边界 KV 尾页 + `<=3` 环表尾行），容量满后自动 LRU 降级至 64 槽 Pinned Host RAM，命中时自动异步晋升回 GPU；配合单次启动的向量化打包/恢复核（`<0.1 ms`），且在恢复时自动清零 `>= (L/4)` 的尾部 `k_comp_i8 / k_comp_scale` 避免稀疏索引残留污染。
  - **正确性与内存检测**：`test_qwen4_ops` 新增 `Test 7: Qwen4PrefixCache`（覆盖分块去重、Tier-2 降级/晋升、图像哈希隔离及比特级状态还原），通过 `compute-sanitizer --tool memcheck` 0 errors 检验；同时在 Python 编码层新增 `EncodeSegment` 分段分词 LRU 缓存（256 项，`>=256` 字符系统提示免重复 BPE，10.8K 提示省去 `~18 ms` CPU 分词耗时）。
- **前缀缓存独立实测（双卡 RTX 3080 20GB，HTTP SSE 端到端）**：
  - **5,935 tokens 共享系统/代码库提示**：Cold TTFT **`994.1–1,008 ms`** -> Cached（`5,899 / 5,935 = 99.4%` 命中）**`30.4–30.7 ms`**（**`32.4–33.0×` TTFT 加速**）。
  - **10,791–10,799 tokens 长上下文（Sparse Indexer `>2048` 激活）**：全冷 TTFT **`1,786 ms`**（跨前缀复用 4,096 tok 时 `1,131 ms`）-> Cached（`10,759 / 10,791 = 99.7%` 命中）**`32.1–32.3 ms`**（**`35.0–55.3×` TTFT 加速**）。
  - **三轮 Claude Code Agent 连续对话（`6,266 -> 6,402 -> 6,521` tokens）**：缓存命中率递增 **`98.1% -> 99.1% -> 99.4%`**，TTFT 稳定在 **`56.7 -> 51.9 -> 48.1 ms`**，单流 Decode **`259.7 -> 297.4 -> 298.8 tok/s`**。

### 9.2 低并发（`C = 1, 2, 4`）端到端瓶颈诊断与演进

使用 `packages/serve/benchmarks/bench_e2e_low_concurrency.py`（Anthropic `/v1/messages` 流式 SSE，`~6.2K` 共享系统前缀 + 不同用户问题，`max_tokens = 128`，双卡 RTX 3080 20GB）系统对比四阶段端到端演进：

| 并发与场景（`~6.2K` 输入，`128` 输出） | 阶段 1：串行冷启动（无缓存，`B=1`） | 阶段 2：串行 + Prefix Cache（`B=1`） | 阶段 3：连续批处理初版（`B=1..4` 分段图） | **阶段 4：Batched GDN + 整步单 CUDA Graph + `K(B)` 调优** | 相对串行冷启动收益 |
| --- | --- | --- | --- | --- | --- |
| **`WarmPrefix C=1`** | TTFT `1,022 ms`，总耗时 `1,505 ms`，`85.0 tok/s` | TTFT `61.0 ms`，TPOT `3.97 ms`（`252 tok/s`），`226.5 tok/s` | TTFT `60.4 ms`，TPOT `4.52 ms`，`201.9 tok/s` | **TTFT `57.8 ms`，TPOT `3.79 ms`（`263.5 tok/s`），总耗时 `539.7 ms`，`237.1 tok/s`** | **TTFT `17.7×`，E2E `2.79×`** |
| **`WarmPrefix C=2`** | max TTFT `2,579 ms`，总耗时 `3,072 ms`，`83.3 tok/s` | max TTFT `638.0 ms`，总耗时 `1,151 ms`，`222.5 tok/s` | max TTFT `125.2 ms`，TPOT `5.98 ms`（`167 tok/s/req`），`289.9 tok/s` | **TTFT `90.6/123.0 ms`，TPOT `5.15 ms`（`194.2 tok/s/req`），总耗时 `756.9 ms`，`338.2 tok/s`** | **max TTFT `21.0×`，E2E `4.06×`**（超暖串行 `+52%`） |
| **`WarmPrefix C=4`** | max TTFT `5,581 ms`，总耗时 `6,054 ms`，`84.6 tok/s` | max TTFT `1,630.4 ms`，总耗时 `2,170 ms`，`236.0 tok/s` | max TTFT `239.9 ms`，TPOT `8.33 ms`（`120 tok/s/req`），`411.7 tok/s` | **TTFT `147.3/230.9 ms`，TPOT `7.30 ms`（`137.0 tok/s/req`），总耗时 `1,115.4 ms`，`459.0 tok/s`** | **max TTFT `24.2×`，E2E `5.43×`**（超暖串行 `+94.5%`） |
| **`ColdPrefix C=4`（无共享前缀）** | max TTFT `5,581 ms`，总耗时 `6,054 ms`，`84.6 tok/s` | — | max TTFT `4,166 ms`，总耗时 `5,149 ms`，`99.4 tok/s` | **max TTFT `4,166 ms`，总耗时 `5,081 ms`，`100.8 tok/s`** | 4× 6K 冷 Prefill 占 80% 耗时，受限于双卡 Prefill 算力/PCIe 带宽 |

### 9.3 `nsys` 剖析与针对性算子/图优化明细（`ctx = 6,866` 稀疏激活）

对阶段 3 的 `B=4, K=1 (T=8)` 稳态 Decode 执行 `nsys profile --cuda-graph-trace=node` 剖析（单步 `12.80–13.00 ms`，2,234 kernels/step），精确定位三大非 Roofline 瓶颈并逐一消除：

1. **GDN 4 槽串行低占用启动（`1.500 ms/step`，600 launches/step）**：
   - 原实现按槽位循环启动 `copy_strided_qkv_rows`（120×）+ `gdn_conv_l2norm_gates`（120×）+ `gdn_recurrence`（240×）+ `gdn_commit_conv_state`（120×）。
   - 在 `packages/kernels/sm86/src/gdn.cu` 新增 `grid.y/z = B` 多槽批处理核并把 `qkv_raw` 保存直接融合进卷积核（`test_gdn` 新增 `B=4, W=2` 比特级一致性单测），将 **600 次启动压降至 120 次**（单步 GDN 节省 `~0.7 ms`）。
2. **`index_qk_proj` 未合批（47 次/步）+ 10L FullAttn 打断 CUDA Graph（514 次 Eager 启动，`0.54 ms` gap）**：
   - 将 `index_qk_proj` 提到槽位循环外按 `T = B*W` 单次合批计算（47 -> 12 次/步，减少 4× 权重读）；
   - 为 `qwen4_indexer_prep`、`launch_indexer_topk_blocks` 和 `launch_int8_kv_flash_decode` 增加设备端 `d_kv_len_before` 与粗粒度桶化网格（`test_sparse_attn` 校验与宿主标量路径一致），将 **全部 40 层 Main + Verify Tail + 30L 批处理 Fast Commit 合并为 1 个整步单 CUDA Graph**，MTP Draft 合并为 **1 个整步单 CUDA Graph**（`B=1` 与 `B=2..4` 同步受益）。
   - `nsys` 复测验证（`B=4, K=1`）：每步 Graph 启动次数从 **`23` 降至 `2`**（Verify 整步图 `9.94 ms` + Draft 整步图 `0.73 ms`），Eager kernel 启动数从 **`514` 降至 `57`**（仅剩变长 MTP Catch-Up `0.29 ms`），GPU Active 利用率从 `91.1%` 提升至 **`93.4%`**。
3. **自适应批大小 MTP 深度 `K(B)` 调优**：
   - 实测 `bench_qwen4_e2e --batch-sweep`（`ctx = 6,866`）表明 `B=2` 下 `K=2 (T=6)` 单步 `10.20 ms`（`448.3 tok/s`，`224.1 tok/s/req`）显著优于 `K=3 (T=8)` 的 `11.39 ms`（`356.7 tok/s`），将 `AsyncServingEngine` 调度策略调整为 `B=1 -> K<=3/7, B=2 -> K=2, B=3..4 -> K=1`。

**纯 GPU 稳态批处理 Decode 实测汇总（`bench_qwen4_e2e --batch-sweep`, `ctx = 6,866`）**：

| 批大小与配置 | 优化前（分段图） | **优化后（Batched GDN + 整步单图）** | 单用户吞吐 / TPOT | 聚合 Decode 吞吐 |
| --- | --- | --- | --- | --- |
| `B=1, K=0 (T=1)` | `5.88 ms/step` (`170.1 tok/s`) | **`5.74 ms/step`** | `174.1 tok/s` / `5.74 ms` | **`174.1 tok/s`** |
| `B=1, K=3 (T=4)` | `9.15 ms/step` (`245–308 tok/s`) | **`9.00 ms/step`** | **`338.7 tok/s`** / **`2.95 ms`** | **`338.7 tok/s`** |
| `B=2, K=2 (T=6)` | `10.58 ms/step` (`426.9 tok/s`) | **`10.20 ms/step`** | **`224.1 tok/s`** / **`4.46 ms`** | **`448.3 tok/s`** |
| `B=3, K=1 (T=6)` | `10.83 ms/step` (`476.4 tok/s`) | **`10.07 ms/step`** | **`171.5 tok/s`** / **`5.83 ms`** | **`514.6 tok/s`** |
| `B=4, K=0 (T=4)` | `9.03 ms/step` (`442.8 tok/s`) | **`8.24 ms/step`** | `121.3 tok/s` / `8.24 ms` | **`485.2 tok/s`** |
| `B=4, K=1 (T=8)` | `12.64 ms/step` (`525.5 tok/s`) | **`11.44 ms/step`** | **`154.1 tok/s`** / **`6.49 ms`** | **`616.5 tok/s`** |

### 9.4 当前残余端到端瓶颈结论（Roofline 边界）

在 `B = 1..4` 整步单图与双层前缀缓存落地后，剩余耗时已逼近当前硬件平台（`2 × RTX 3080 20GB` + PCIe `host_mapped_shm`）的物理下界：
1. **稳态 Decode 阶段（`B=4, K=1`, `11.44 ms/step`）**：93.4% GPU 活跃时间中，40L NVFP4 MoE（`2.37 ms`，98% DRAM 带宽）、W8A8 Linear + LMHead（`~2.2 ms`，85–98% DRAM 带宽）、84 次双卡 PCIe AllReduce（`1.56 ms`，PCIe 延迟下界）与 86 次 mHC 混合（`1.62 ms`）合计占去 `>75%` 耗时；剩余 `0.77 ms` 为三段 CPU-GPU 同步切换（Verify->CatchUp->Draft->Verify）。
2. **冷前缀高负载场景（`ColdPrefix-C4`）**：4 路无共享前缀 6K 提示需合计 `~4.0 s` Prefill 计算（`~5,900 tok/s` 受双卡 Prefill 算力及 80 次大张量 PCIe AllReduce 限制），占总耗时 80%；在真实单人 Agent 场景中该瓶颈已被 Prefix Cache 消除（TTFT `1,000 ms -> 30–58 ms`），后续如需进一步改善多路冷长输入并存时的首字延迟与流式平滑度，可在 `IServingBackend` 演进为分块交错 Chunked Prefill。

### 9.5 Claude Code 2.1.352 实机全链路接入验证

完成对 Claude Code 2.1.352 真实线协议的适配（支持 `temperature: null`、`thinking.type="adaptive"`、`output_config.effort` 覆盖 `off / low / medium / high / xhigh / max` 且 `disabled` 优先，以及 `message_start / message_delta` 准确上报 Anthropic 标准 `input_tokens` 与 `cache_read_input_tokens`），在双卡 RTX 3080 20GB 上通过本地 `claude -p` 实机跑通全流程（全程 10 次请求均速 **`315.98 tok/s`**，MTP 接收率 **`62.9%`**）：

- **四档思考强度切换（同一质数求和题，无工具）**：
  - `MAX_THINKING_TOKENS=0` (`effort=off`)：`0` thinking chars，`271` 输出 tokens，总耗时 `888.6 ms`（TTFT `44.6 ms`）
  - `--effort low` (`effort=low`)：`309` thinking chars，`549` 输出 tokens，总耗时 `1,769.9 ms`（TTFT `35.4 ms`）
  - `--effort high` (`effort=high`)：`384` thinking chars，`588` 输出 tokens，总耗时 `1,854.0 ms`（TTFT `35.6 ms`）
  - `--effort max` (`effort=xhigh`)：`481` thinking chars，`686` 输出 tokens，总耗时 `2,133.0 ms`（TTFT `35.2 ms`）
- **并行与多轮真实工具调用**：
  - 单轮并行调用 `Read(AGENTS.md)` + `Bash(git rev-parse --short HEAD)` 并准确汇总结果（2 轮共 `1.18 s`，第 2 轮缓存命中 `59.0%`）；
  - 完整非 `--bare` 模式（`~12.5K` 系统提示 + `Read/Glob/Grep/Bash`）：Session 1 冷启动调用 `Grep` 精准定位 `kMaxBatchSlots = 4`（`runner.cu:28`），Turn 2 前缀缓存命中 **`12,547 / 13,584 (92.4%)`**，TTFT 从 **`2,172.7 ms` 降至 `223.0 ms`（`9.7×`）**；
  - 跨会话 Prefix Cache 复用：新开 Session 2 首轮直接命中 **`10,990 / 12,486 (88.0%)`**（TTFT `283.2 ms`），调用带整型参数 `limit: 20` 的 `Read(CMakeLists.txt)`，Turn 2 命中 **`12,537 / 12,865 (97.5%)`**（TTFT **`90.3 ms`，较冷启动 `24.1×`**），整次 2 轮完整工具闭环仅耗时 **`0.75 s`**。

### 9.6 插件化分组 CLI 与双阶段显存/主机 KV Pool 预分配（实机验证）

完成 CLI 与内存管理体系解耦升级，并在双卡 RTX 3080 20GB（62.3 GiB 主机内存）上实机验证：

1. **CLI 子命令分组与模型选项插件化隔离**：
   - 新增统一入口 `edgeng serve | inspect | bench`（兼容 `python -m edgeng_serve.cli --model-dir ...`）；`edgeng serve` 按 `Model & Plugin`、`Server`、`Device & Memory Budget`、`Runtime & Scheduling` 分组，核心层彻底移除模型专用参数。
   - 通过 `BaseModelCodec.register_cli_args()` / `extract_model_options()` 与 C++ `ServingEngineConfig::model_options` 动态注册模型插件参数（`edgeng serve --model-dir <MODEL> --help` 动态展示 `Model Options (qwen4_moe)`），并在后端严格校验未知参数即时报错。
2. **双阶段显存/主机 KV Pool 预分配 + `max_seq_len` 自动推算**：
   - Phase 1 先加载权重（TP2 权重区收敛至 `10.75 GiB/GPU`，回收 `1.25 GiB/GPU` 给 KV Pool）、ViT 与 `384 MiB` 固定计算区，再通过 `cudaMemGetInfo` 实测每卡占用并按 `--max-vram`（单值或逐卡 CSV）或 `--gpu-memory-utilization` 预留图捕获/驱动余量（`512 MiB`）。
   - Phase 2 预分配全部活跃 KV Pool + GPU Prefix Cache + **Tier-2 锁页主机内存 KV Page Pool**（`--host-kv-cache-size auto|0|<SIZE>`，支持 GPU KV Page 自动 D2H 溢出至主机内存并在命中时 H2D 回迁，`test_qwen4_ops` + `compute-sanitizer --tool memcheck` 验证 0 错误、比特级一致）。
   - **实机验证（`edgeng serve --max-vram 18G --host-kv-cache-size 8G --max-batch-size 4 --max-seq-len auto`）**：
     - 自动推算 **`effective_max_seq_len = 135,424` tokens × 4 批处理槽**（对比 `edgeng inspect` 零权重加载静态预估 `142,080` 偏差 `<5%`）；
     - GPU KV Pool **`4.88 GiB/GPU`**（`47,698` 页 = `763,168` KV tokens，含 `13` GPU 快照 + `13,842` 去重前缀页），Tier-2 锁页 Host KV Pool **`7.97 GiB`**（`33` 主机快照 + `32,945` 主机前缀页 = `527K` KV tokens）；
     - 实测完整 Claude Code 2.1.352 工具闭环 + CUDA Graph 捕获后 `nvidia-smi` 显存占用为 **GPU 0 `17,951 MiB` (`17.53 GiB`) / GPU 1 `16,667 MiB` (`16.28 GiB`)**，严格受控在 `--max-vram 18G` (`18,432 MiB`) 预算内，Turn 1 工具回环缓存命中 **`13,484 / 13,488 (99.97%)`**，均速 `289.5 tok/s`。





