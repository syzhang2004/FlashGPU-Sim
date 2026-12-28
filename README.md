# FlashGPU-Sim Extensions: H100 Calibration & Multi-GPU Shared HBM Pool

本仓库按目录完整保留了 **FlashGPU-Sim**（基线提交 `6464b46`）三个阶段的独立版本，所有历史版本均原样保留（初始双版本快照已打标签 `v1.0-initial`）：

| 目录 | 版本说明 | 适用场景 |
| :--- | :--- | :--- |
| [`H100-Calibrated/`](./H100-Calibrated/) | **校准后的单卡 H100 模拟器** *(原始保留)* | 单卡 H100 微架构校准源码、完整补丁（`flashgpu-6464b46.patch`）、参数对照表、探针与校准脚本。 |
| [`2GPU-Shared-HBM/`](./2GPU-Shared-HBM/) | **多 GPU 共享 HBM 内存池（未校准基线版）** *(原始保留)* | 基于原版未校准 H100 配置实现的双 GPU 共享 HBM 池基线版本，用于对照复现。 |
| [`2GPU-Shared-HBM-Calibrated/`](./2GPU-Shared-HBM-Calibrated/) | **校准版多 GPU 共享 HBM 内存池 + 页级自适应 L2 目录（最新）** | 在多 GPU 共享 HBM 池基础上合入已发布 CTA 校准版 H100 补丁与配置，修复通道飞行管道队列耦合，并新增基于共享 TLB 的 **4 KiB 页级 Owner/Shared 自适应 L2 缓存策略**（`-gpgpu_hbm_pool_page_dir 1`）。 |
| [`l2_noc_benchmark/`](./l2_noc_benchmark/) | **真机 H100 SXM5 vs FlashGPU-Sim L2/NoC 实测带宽套件** | 8 组正交 CUDA/Hopper 算子源码（[`l2_noc_bench.cu`](./l2_noc_benchmark/l2_noc_bench.cu)）、一键编译/真机/6 档频率扫描与误差对比脚本，以及真实 H100 SXM5（1980.1 MHz）与 48 项仿真对比数据。 |
| [`excalidraw/`](./excalidraw/) | **架构演进、队列解耦、方案 D 与真机对比 Excalidraw 图集** | 包含 6 张工程技术版图（`01`–`06`）与 6 张通俗故事 + 初中数学版图（`eli5/01`–`06`），可直接拖入 Excalidraw 浏览与编辑。 |

> 说明：所有目录均已排除 `build/`、`lib/`、`__pycache__/` 等编译产物与运行日志，拉取后按各目录说明编译即可运行。

---

## 1. 最新版本：`2GPU-Shared-HBM-Calibrated/`

相对原版 `2GPU-Shared-HBM/`，主要包含 3 项核心改进：

1. **合入已发布 CTA 校准版 H100 补丁与配置**：合并 21 个源码与配置文件改动（`gpgpu_clock_domains 1980:3660:3660:2619`、`dram_latency 378`、`gpgpu_frfcfs_dram_sched_queue_size 13`、L1/L2/SMEM 延迟、`cp.async`/TMA 流水线、iSLIP 仲裁、`half.h` 偶舍入与精确 CUDA Event 计时）。
2. **解耦 HBM 池飞行管道队列深度**（`src/gpgpu-sim/hbm_pool.cc`）：将 `m_channel_queue_depth` 从单卡 DRAM FR-FCFS 调度深度（`13`）解耦并绑定到 `m_queue_depth`（默认 `512`），消除 `dram_latency=378` 下的虚假入口队列反压（CUTLASS GEMM 提速 **2.47×～6.33×**），同时完整保留底层 `dram_t` 内部深度 `13` 与 `09_backpressure` 反压语义。
3. **新增页级 Owner/Shared 自适应 L2 目录**（`-gpgpu_hbm_pool_page_dir 1`）：
   - 按 4 KiB 页粒度记录状态（`UNOWNED → PRIVATE(owner) → SHARED`），每页仅需 7 bit（< 0.025% 存储开销），对 CUDA 程序完全透明。
   - **单卡私有页**：允许本地 L2 全速 Write-Back + Write-Allocate，保住 Split-K 规约与本卡中间激活的 L2 局部性；
   - **跨卡共享页**：首次被其他 GPU 访问时自动降级，将原 Owner L2 中该页的脏扇区真实写回共享 HBM 池，此后写穿透并按行失效其他 GPU 的 L2 副本。

### 核心消融实验结果（校准 H100 配置，5 TB/s 共享池）

| 算子 | 校准单卡 (`baseline`) | 全写绕过共享池 (`page_dir=0`) | **页级目录共享池 (`page_dir=1`)** | 关键提升 |
| :--- | ---: | ---: | ---: | :--- |
| **`cutlass_32_1024_2048`** | 主 7,047 / 规约 5,012<br>总 **12,059 拍** (6.09 μs) | 主 7,072 / 规约 8,545<br>总 15,617 拍 (7.89 μs) | 主 **6,688** / 规约 **5,011**<br>总 **11,699 拍** (**5.91 μs**) | 规约快 **1.71×**（与单卡差 -1 拍）；HBM 流量 **-33.3%**；总耗时反超单卡 **3.0%** |
| **`cutlass_8_5760_2880`** | 主 29,678 / 规约 3,777<br>总 **33,455 拍** (16.90 μs) | 主 21,570 / 规约 5,729<br>总 27,299 拍 (13.79 μs) | 主 **21,128** / 规约 **3,780**<br>总 **24,908 拍** (**12.58 μs**) | 规约快 **1.52×**（与单卡差 +3 拍）；总耗时反超单卡 **25.6%** |
| **`triton_32_1024_2048`** | 主 7,575 / 规约 3,632<br>总 **11,207 拍** (5.66 μs) | 主 7,813 / 规约 4,412<br>总 12,225 拍 (6.17 μs) | 主 **7,431** / 规约 **3,634**<br>总 **11,065 拍** (**5.59 μs**) | 规约快 **1.21×**（与单卡差 +2 拍）；HBM 流量 **-20.5%**；总耗时反超单卡 **1.3%** |
| **`02_cross_gpu`** | — | 6,160 拍 (`PASS`) | **5,458 拍** (`PASS`) | 快 **11.4%**，流量 **-33.3%**（精准降级 64 页 / 刷回 8,192 脏扇区） |
| **`03_tensor_parallel`** | — | 12,825 拍 (`PASS`) | **11,381 拍** (`PASS`) | 快 **11.3%**，共享池总流量 **-47.1%**（仅 0.77% 页跨卡降级） |

### 编译与运行

```bash
cd 2GPU-Shared-HBM-Calibrated
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./setup_environment
make -j "$(nproc)"
./testbench/run.sh 02
```

在 `gpgpusim.config` 中追加以下配置即可开启页级自适应 L2 目录（设为 `0` 可做消融对照）：

```text
-gpgpu_hbm_pool 1
-gpgpu_hbm_pool_page_dir 1
```

---

## 2. 真机 H100 SXM5 vs FlashGPU-Sim：L2 与 NoC 带宽对比套件（`l2_noc_benchmark/`）

[`l2_noc_benchmark/l2_noc_bench.cu`](./l2_noc_benchmark/l2_noc_bench.cu) 实现了一套同时兼容真机 Hopper（`sm_90a`）与 FlashGPU-Sim 的 8 组正交 L2/NoC 微基准（另附 `hbm_cold_read` 与 `clock_probe`）：
- `l2_ldg_read`、`l2_ldg_write`、`l2_ldg_rw`、`l2_cpasync_read`、`l2_tma_read`、`l2_tma_reuse`、`noc_broadcast_read`、`noc_strided_read`

在真实 **NVIDIA H100 80GB HBM3 SXM5（700W，132 SM，实测 1980.1 MHz）** 与 **FlashGPU-Sim 6 档 `(f_ICNT : f_L2)` 频率扫描（48/48 项全通过，同构 2 MiB / 264 CTAs，0.00% L2 Miss）** 下的实测结论：
- **核心 TMA 复用路径（`l2_tma_reuse`）**：真机 **9.97 TB/s** vs 模拟器 `3660:3660` **10.07 TB/s（+1.0%）**；`3660:3020` 为 **9.46 TB/s（-5.1%）**；`3300:3020` 双 TMA 同步收敛至 **±7%**；降回 `1980:1980` 则暴跌至 **6.59 TB/s（-33.9%）**。
- **结构性偏差发现**：真机 L2 写仅 **3.78–4.04 TB/s**（约为读的一半），模拟器读写等宽达 **8.13 TB/s（+115%）**；真机 `noc_broadcast_read` 达 **10.14–13.64 TB/s**、`noc_strided_read` 达 **10.03 TB/s**，模拟器普通 LDG 受 SM 单槽限制锁死在 **~6.9 TB/s**。
- 完整脚本、实测 JSON 与复现说明见 [`l2_noc_benchmark/README.md`](./l2_noc_benchmark/README.md)，配套可视化图表见 [`excalidraw/`](./excalidraw/)。

---

## 3. 历史保留版本

- **[`H100-Calibrated/`](./H100-Calibrated/)**：单卡 H100 校准版源码（`simulator/`）、完整补丁与参数对照（`flashgpu-changes/`）、校准脚本与 [`阶段总结.md`](./H100-Calibrated/阶段总结.md)。
- **[`2GPU-Shared-HBM/`](./2GPU-Shared-HBM/)**：原未校准版多 GPU 共享 HBM 内存池源码与 10 个双卡测试用例（详细说明见 [`2GPU-Shared-HBM/README.md`](./2GPU-Shared-HBM/README.md)）。
- **版本标签**：
  - `v1.0-initial`（`f60a495`）：最初仅含 `H100-Calibrated/` 与 `2GPU-Shared-HBM/` 的基线快照；
  - `v2.0-calibrated-pagedir`（`fb9f259`）：合入 `2GPU-Shared-HBM-Calibrated/`（H100 CTA 校准 + 队列解耦 + 方案 D 页级目录）；
  - `v2.1-l2-noc-bench`：新增 `l2_noc_benchmark/` 8 算子真机/模拟器带宽对比套件与 `excalidraw/` 图集。
