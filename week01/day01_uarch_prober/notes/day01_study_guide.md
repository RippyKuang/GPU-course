# Day 01 精读导学与实战手册：SM 四分区微架构与 `clock64()` 缓存延迟探针

> **战役阶段**：第一战役 · Week 1 · Day 01【M1】  
> **精读坐标**：
> - 《PMPP 5th (2027)》Ch. 4（书 pp. 67–92 / PDF pp. 95–120）：GPC/SM 四分区、Thread Block Cluster、Wave 尾效应、独立线程调度 `__syncwarp`、Occupancy 性能悬崖、Ch. 4.10 习题 8
> - 《CUDA for LLMs (2027)》Ch. 2.5–2.7 & Ch. 3.1（书 pp. 25–40 / PDF pp. 46–61）：1D/2D/3D 索引线性化与 CPU Oracle 真值对照纪律
> - 工业机制：CUTLASS Profiler (`cutlass/tools/profiler`) 大工作集 L2 缓存清刷策略

---

## 1. 本机实测微架构档案：RTX 4060 Laptop (`sm_89`) vs RTX 3090 (`sm_86`) vs H100 (`sm_90`)

以下 **RTX 4060 Laptop GPU** 列全部来自本机 `./build/device_inspector` 实测输出（CUDA 12.8）：

| 微架构参数 | 本机 RTX 4060 Laptop (`sm_89`) **实测** | RTX 3090 (`sm_86`) 参考 | Hopper H100 SXM (`sm_90`) 教材基准 |
|---|---:|---:|---:|
| SM 数量 | **24 SMs** | 82 SMs | 132 SMs (8 GPCs) |
| 单 SM FP32 核心 / 四分区结构 | **128 cores / SM**（4×32 分区） | 128 cores / SM（4×32 分区） | 128 cores / SM（4×32 分区） |
| Boost 频率 | **2010.0 MHz** | ~1695 MHz | ~1980 MHz |
| Max Threads / SM（最大驻留 Warp） | **1536 (48 warps)** | 1536 (48 warps) | 2048 (64 warps) |
| Max Blocks / SM | **24 blocks** | 16 blocks | 32 blocks |
| Max Threads / Block | **1024** | 1024 | 1024 |
| Registers / SM (32-bit) | **65,536**（每分区 16,384） | 65,536（每分区 16,384） | 65,536（每分区 16,384） |
| Shared Memory / SM | **100 KiB**（单 Block opt-in 99 KiB） | 100 KiB | 228 KiB |
| **L2 Cache 容量** | **32.00 MiB (33,554,432 B)** | **6.00 MiB** | **50.00 MiB** |
| 显存位宽与理论峰值带宽 | **128-bit GDDR6 @ 16 Gbps → 256.03 GB/s** | 384-bit GDDR6X → 936.2 GB/s | HBM3 → 3,350 GB/s |

> **关键发现（直接对应面试自测 Q07）**：本机 RTX 4060 Laptop 拥有高达 **32.00 MiB 的超大 L2 缓存**（是 RTX 3090 6 MiB L2 的 **5.33 倍**！），而 GDDR6 真实显存峰值带宽仅 **256.03 GB/s**。因此：
> 1. 任何工作集 ≤ 32 MiB 的算子在本机都会被 L2 吞下，测出远超 256 GB/s 的“L2 伪带宽”；
> 2. 测真实 DRAM 带宽或冷延迟前，必须像 CUTLASS Profiler 一样使用远超 L2 的清刷缓冲区（本项目 `L2CacheFlusher` 固定 `max(4 * L2, 128 MiB) = 128 MiB`）。

---

## 2. 《PMPP 5th》Ch. 4 四大微架构核心支柱

### 2.1 GPC → SM 四分区（Processing Blocks）与 Hopper Thread Block Cluster
- **SM 四分区（Sub-partitions）**：现代 NVIDIA SM（Ampere/Ada/Hopper）内部并非一整块大 SIMD，而是拆成 **4 个 Processing Blocks（子分区）**。每个子分区拥有：
  - 1 个独立的 **Warp Scheduler** + 1 个 **Instruction Dispatch Unit**
  - **16,384 个 32-bit 寄存器**（4 分区合计 65,536）
  - 专属计算管线（如 32 个 FP32 ALU、Tensor Core 等）
- **静态归属**：Block 内的 Warp 按 `warp_id % 4` 静态分配给 4 个子分区。因此若一个 Block 只有 1 个 Warp（32 线程），其余 3 个子分区的调度器在该 Block 上无法发射指令——**单个 Block 至少应包含 4 个 Warp（128 线程）才能吃满一个 SM 的 4 个发射口**。
- **Hopper+ 新增（PMPP 5th Ch. 4.2–4.3）**：多个 SM 组成 **GPC**；同一个 **Thread Block Cluster** 内的多个 Block 保证被共同调度到同一个 GPC，可通过 Cooperative Groups 同步并互相访问 **Distributed Shared Memory（DSMEM）**。

### 2.2 块调度、透明可扩展性与 Wave Quantization（波次尾效应）
- 单个完整波次（1 Full Wave）能并发驻留的 Block 数为：
  $$\text{Blocks}_{\text{wave}} = N_{\text{SM}} \times \text{ActiveBlocks}_{\text{per SM}}$$
- **本机 RTX 4060 实测算例**（`blockSize = 256`，低寄存器 Kernel 驻留 `6 blocks/SM`）：
  - 1 个满波次 = $24 \times 6 = 144$ blocks（SM 利用率 100%）
  - 若 Grid 为 **145 blocks**，第 145 个 Block 必须单独开启第 2 个波次，23 个 SM 全程空转，两波平均 SM 利用率瞬间腰斩至 $\frac{145}{2 \times 144} = 50.3\%$！
- 这就是面试题 **Q05（Compute SOL 与 Memory SOL 双低）** 的头号嫌疑犯：**Wave Quantization 尾效应**。

### 2.3 多维 Block 的 Warp 线性化与 Volta+ 独立线程调度（`__syncwarp`）
- **线性化顺序**：无论 1D/2D/3D Block，硬件切分 32 线程 Warp 前都先按 **`z` 最慢 → `y` 次之 → `x` 最快** 的行主序展平：
  $$\text{linear\_tid} = \text{threadIdx.z} \cdot (\text{blockDim.y} \cdot \text{blockDim.x}) + \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.x}$$
  - 相邻 `threadIdx.x` 必然落在同一个 Warp 的连续 Lane 上！
- **控制发散（Control Divergence）**：同一 Warp 内线程走向不同 `if/else` 分支时，SIMD 硬件必须串行/分趟执行各路径，未命中路径的 Lane 被掩码屏蔽。大数组边界检查 `if (i < n)` 只影响最后一个 Warp，因此数据规模大时开销 < 1%。
- **Volta+ 独立线程调度（Independent Thread Scheduling）**：
  - Pascal 及以前架构，同 Warp 发散路径严格按锁步顺序执行并在汇合点隐式重收敛；
  - **Volta 及之后（含 3090 `sm_86`、4060 `sm_89`）**，每个线程维护独立的 PC 与调用栈，不同分支路径可以**交错并发执行**，硬件**不再保证发散后隐式重收敛**！
  - 因此凡是依赖 Warp 内阶段同步或数据可见性的代码，必须显式调用 `__syncwarp(mask)`（即便 `blockDim == 32`，也不能省掉同步原语，参见 PMPP Ch. 4 习题 5）。

### 2.4 动态资源分区与 Occupancy 性能悬崖（本机实测验证！）
SM 的四大动态受限资源为：**Block 槽位**、**Thread/Warp 槽位**、**寄存器堆（65,536 regs/SM）**、**Shared Memory**，取四者木桶短板决定 $\text{ActiveBlocks}_{\text{per SM}}$。

下面是本机 **RTX 4060 Laptop (`sm_89`, 48 warps/SM, 24 blocks/SM)** 刚刚通过 `device_inspector` 实测出来的两张真实 Occupancy 悬崖表：

1. **低寄存器 Kernel（`numRegs = 8`）—— 暴露 Block 槽位与整除悬崖**：

| BlockSize | Warps/Blk | ActiveBlks/SM | ActiveWarps/SM | Occupancy | 受限因素 |
|---:|---:|---:|---:|---:|---|
| 32 | 1 | 24 | 24 / 48 | **50.0%** | Block 槽位上限（24 blocks/SM） |
| 64 / 128 / 256 / 512 / 768 | 2 / 4 / 8 / 16 / 24 | 24 / 12 / 6 / 3 / 2 | 48 / 48 | **100.0%** | 满载（注意 `768×2 = 1536` 在 `sm_89` 上是满的，而 H100 上只有 75%！） |
| **1024** | 32 | **1** | **32 / 48** | **66.7%** | **Thread 槽位整除悬崖**（`1536 / 1024 = 1`！与 H100 上 1024 满载相反！） |

2. **高寄存器 Kernel（`numRegs = 48`）—— 暴露 SM 四分区寄存器粒度悬崖**：

| BlockSize | Warps/Blk | ActiveBlks/SM | ActiveWarps/SM | Occupancy | 受限因素 |
|---:|---:|---:|---:|---:|---|
| 64 / 128 / 256 | 2 / 4 / 8 | 20 / 10 / 5 | 40 / 48 | **83.3%** | 寄存器堆上限（每分区 $16384 / (48 \times 32) = 10$ warps → $4 \times 10 = 40$ warps） |
| 512 | 16 | 2 | 32 / 48 | **66.7%** | 寄存器整块分配悬崖（3 个 Block 需 48 warps > 40 warps 上限） |
| **768** | 24 | **1** | **24 / 48** | **50.0%** | **极端悬崖**（2 个 Block 需 48 warps > 40 warps 上限，只能放 1 个 Block） |

---

## 3. 《C4LLM》Ch. 2.5–2.7 & Ch. 3.1：3D 索引映射与 CPU Oracle 铁律

1. **为什么 `x` 必须对应最内层连续维度（`width/col`）**？
   - 结合 §2.3，同一 Warp 内相邻 Lane 的 `threadIdx.x` 连续递增；
   - 行主序展平公式 `idx = z * (H * W) + y * W + x` 中，`x` 步长为 1（4 字节 float 连续），从而天然保证后续的**合并访存（Coalesced Memory Access）**；如果把 `x` 错绑到 `depth`，同 Warp 相邻线程地址间隔 `H * W * 4` 字节，带宽将暴跌 10 倍以上。
2. **向上取整与全轴边界守卫**：
   - `grid.x = (W + block.x - 1) / block.x`（同理 `y -> H`, `z -> D`）
   - 必须检查 `if (x < W && y < H && z < D)`，防止非整除尺寸尾部线程静默越界。
3. **CPU Oracle 真值铁律（CPU → GPU → Verify）**：
   - 任何新 Kernel，先写一段单线程、无优化、一眼可证正确的 CPU 参考实现作为 Oracle；
   - 测试尺寸故意选择**素数/非 2 次幂**（如 Ex01 中的 `D=19, H=131, W=259`），GPU 输出必须逐元素比对 Oracle 误差。

---

## 4. `clock64()` Pointer-Chasing 延迟探针原理与三大陷阱

GPU 平时靠海量 Warp（TLP）和同时发射多个独立 Load（MLP）掩盖几百周期的显存延迟。要测出各级存储的**真实物理延迟（Latency in Cycles）**，必须把并发彻底清零：
- 启动 `<<<1, 1>>>`（单 Block 单线程，TLP = 1）；
- 构造串行数据依赖链 `idx = chase_buf[idx]`（下一跳地址必须等上一跳 Load 返回才知道，MLP = 1）。

### 写探针必避的三大微架构/编译器陷阱
1. **陷阱一：`-O3` 死代码消除（DCE）与激进展开**
   - 若最终 `idx` 未写回全局内存 `*out_sink = idx`，`nvcc -O3` 会把整个追逐循环直接删光！
   - 若不加 `#pragma unroll 1`，编译器可能展开循环改变分支/指令缓存形态。
2. **陷阱二：硬件流式预取器作弊（L2 Prefetcher）**
   - 简单的线性步长访问在 DRAM 阶段容易被 L2/显存控制器预取命中，导致延迟偏低。
   - 我们在 **实验 A** 的 Host 端采用 **Sattolo 单环随机置换算法**，在选定工作集内的所有 128B Cache Line 槽位之间构造唯一随机哈密顿环，彻底击败硬件预取；**实验 B** 则固定 256 MiB 大缓冲扫描步长 `16 B → 2 MiB`，专门暴露 32B Sector、128B Line 与 4 KiB / 2 MiB 页表 **TLB Miss** 延迟。
3. **陷阱三：Scoreboard 异步记分牌与 `CS2R` 提前采样（最隐蔽！）**
   - 在 NVIDIA GPU 硬件中，`LDG.E` 发射后会挂上 Long Scoreboard 屏障号，**只有消费目标寄存器的后续指令才会等待该屏障**；
   - 读取时钟计数器 `clock64()` 编译为 `CS2R SR_CLOCKLO`，它**不依赖 `idx` 寄存器**，如果不加约束，Warp Scheduler 会在最后一次 `LDG` 尚未返回时就提前发射第二个 `CS2R`，或者编译器把 `clock64()` 重排到循环前！
   - **解法**：
     - 起始 `clock64()` 前用 `asm volatile("" : "+r"(idx) :: "memory");` 隔离 Warmup；
     - 结束 `clock64()` **之前**，强制消费最终 `idx`（例如先写 `*out_sink = idx;` + `asm volatile("" : "+r"(idx) :: "memory");`，或用 `idx` 构造数据依赖后再采样 `stop = clock64()`），并用 `./scripts/dump_sass.sh` 肉眼审计 `sm_89` SASS 确认！

---

## 5. 今日脚手架闯关清单（请动手补全）

编译与运行命令（在 `week01/day01_uarch_prober` 目录下执行，或从仓库根目录指定路径）：

```bash
cmake --build week01/day01_uarch_prober/build -j
./week01/day01_uarch_prober/build/ex01_3d_oracle
./week01/day01_uarch_prober/build/uarch_prober
./week01/day01_uarch_prober/scripts/dump_sass.sh sm_89
```

- **闯关 1（`src/ex01_3d_oracle.cu`）**：完成 `TODO(Day01-Ex1a)` 与 `TODO(Day01-Ex1b)`，跑出 `[PASS] All 644651 elements match CPU Oracle! max_abs_err = 0.000e+00`。
- **闯关 2（`src/uarch_prober.cu`）**：完成 `pchase_latency_kernel` 中的 `TODO(Day01-Ex2)`（约 15 行），运行 `./build/uarch_prober` 观察本机 RTX 4060 的 L1 (~30 cycles) → L2 (~200 cycles，且在 **32 MiB** 处出现悬崖！) → GDDR6 DRAM (>400 cycles) 阶梯，并运行 `./scripts/dump_sass.sh sm_89` 检查 SASS 循环体。
- **闯关 3（《PMPP 5th》Ch. 4.10 第 8 题）**：作答下方习题。

---

## 6. 必做课后题：《PMPP 5th》Ch. 4.10 第 8 题（原题，待作答核对）

> **Exercise 8 (PMPP 5th, p. 92 / PDF p. 120)**：  
> 某 GPU 单 SM 硬件上限为：**2048 threads/SM**、**32 blocks/SM**、**64 K (65,536) registers/SM**。请判断以下三种 Kernel 配置能否达到 **100% Full Occupancy**；若不能，指出具体受限因素（Limiting Factor）以及实际 Occupancy：
> - **a.** `128 threads/block`，`30 registers/thread`
> - **b.** `32 threads/block`，`29 registers/thread`
> - **c.** `256 threads/block`，`34 registers/thread`

**分析公式提示**（先独立手算，不看答案）：
$$\text{Blks}_{\text{threads}} = \left\lfloor \frac{2048}{B} \right\rfloor, \quad \text{Blks}_{\text{slots}} = 32, \quad \text{Blks}_{\text{regs}} = \left\lfloor \frac{65536}{B \times R} \right\rfloor$$
$$\text{ActiveBlks} = \min(\text{Blks}_{\text{threads}}, \text{Blks}_{\text{slots}}, \text{Blks}_{\text{regs}}), \quad \text{Occupancy} = \frac{\text{ActiveBlks} \times B}{2048}$$

**你的作答区**：
- a: （待填写）
- b: （待填写）
- c: （待填写）

---

## 7. 双卡内存延迟实测对照表（待填入本机 4060 实测；3090 后续补测）

| 存储层级 | 预期工作集范围 (4060 / 3090) | RTX 4060 Laptop (`sm_89`) 实测 Cycles | RTX 3090 (`sm_86`) 实测 Cycles | 关键观察 |
|---|---|---:|---:|---|
| L1D Cache Hit | ≤ 32–64 KiB | 待填入 | 待补测 | 预期 ~28–35 cycles |
| L2 Cache Hit | 256 KiB – 16 MiB (4060) / 4 MiB (3090) | 待填入 | 待补测 | 预期 ~180–230 cycles；观察 4060 32 MiB 拐点 |
| GDDR6 / 6X DRAM | ≥ 64–128 MiB | 待填入 | 待补测 | 预期 >400 cycles |
| Large-Stride TLB Miss | 256 MiB, Stride 4 KiB → 2 MiB | 待填入 | 待补测 | 观察页表 TLB Miss 附加周期 |

---

## 8. 通关后将解锁的 Day 01 变体进阶练习（预览）
完成以上 3 项闯关并一起做完 SASS 审计后，我们将解锁 3 道针对性的工业级变体挑战：
1. **变体 A（PTX 缓存修饰符实验）**：用内联 PTX `ld.global.cg`（绕过 L1 直读 L2）对比 `ld.global.ca`，在 16 KiB 工作集上亲眼把 L1 Hit 的 ~30 cycles 变成 L2 Hit 的 ~200 cycles！
2. **变体 B（MLP 并发度 vs 延迟掩盖）**：把 1 条指针追逐链扩成 $k=1, 2, 4, 8$ 条独立链（单线程 ILP/MLP 扫描），实测单线程在 L2 / DRAM 下的吞吐爬坡拐点！
3. **变体 C（3D 索引反例实验）**：在 `ex01_3d_oracle.cu` 中故意交换 `x/z` 维度映射，结合 `cudaEvent` / `ncu` 观察非合并访存带来的实测带宽塌方。
