# FlashGPU-Sim Extensions: H100 Calibration & Multi-GPU Shared HBM Pool

本仓库整理并保存了两套基于 **FlashGPU-Sim**（基线提交 `6464b46`）构建的模拟器方案：

| 目录 | 方案内容 | 核心说明 |
| :--- | :--- | :--- |
| [`H100-Calibrated/`](./H100-Calibrated/) | **校准后的 H100 FlashGPU 模拟器** | 基于单卡 H100 真机测量数据对时钟域、L1/L2/DRAM 延迟、iSLIP 片上网络、`cp.async`/TMA 流水线与 CUDA Event 计时进行校准，并附带完整补丁、参数对照表、微基准探针与校准脚本。 |
| [`2GPU-Shared-HBM/`](./2GPU-Shared-HBM/) | **多 GPU 共享 HBM 内存池方案** | 在 FlashGPU-Sim 上魔改实现多 GPU 共享 HBM 内存池（各自保留 SM、L1、L2 与片上互连，通过共享 HBM 池访问统一全局地址空间），附带 `SM90_H100` 配置与 10 个双 GPU CUDA 验证用例。 |

> 说明：两个目录均已排除 `build/`、`lib/`、`__pycache__/` 等编译中间产物与大型运行日志，拉取后按各子目录说明编译即可运行。

---

## 1. 校准后的 H100 FlashGPU 模拟器（`H100-Calibrated/`）

### 目录结构

- `simulator/`：校准后的 FlashGPU-Sim 完整源码（相对基线 `6464b46` 修改了 22 个文件）。
- `flashgpu-changes/`：校准改动归档：
  - `flashgpu-6464b46.patch`：相对原始基线 `6464b46` 的完整补丁。
  - `simulator.csv`：22 个源码/配置文件的逐项修改说明。
  - `config.csv`：原版 vs 默认校准版 vs 已发布 CTA 版 vs `floor4` vs `service46` 等配置参数对照。
  - `experiments.csv`、`harness.csv`：实验计划与测试框架改动记录。
- `阶段总结.md`：校准阶段验收总结（已发布 CTA 版通过 **54/54** 个 GEMM 算子，平均绝对误差 **5.12%**，最大 **14.18%**，以及后续 155 项 `cp.async` 调优分析）。
- `operator/`：用于微架构建模与真机对齐的 CUDA 探针（`probes/`）及 GEMM 算子脚本（`gemm/`）。
- `calibrate.py`、`batch.sh`、`collect.sh`、`run.sh`、`summarize.py`、`cpasync_*.py`：校准自动化脚本与结果汇总工具。
- `result.csv`、`anchors.csv`、`anchor-comparison.csv`、`verified-anchors.csv`、`probe-comparison.csv`：校准锚点与全量对照数据。

### 编译方法

```bash
cd H100-Calibrated/simulator
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./setup_environment
make -j "$(nproc)"
```

---

## 2. 多 GPU 共享 HBM 内存池方案（`2GPU-Shared-HBM/`）

### 核心特性

- 两个（或可配置数量）模拟 GPU 各自保留独立的 SM、L1、L2 和片上互连，通过共享 HBM 内存池访问同一全局地址空间（GPU 0 分配的设备指针可直接供 GPU 1 读写）。
- 通过 `-gpgpu_hbm_pool 1` 开启共享池模式（关闭时退回单卡模式）；核心实现位于 `src/gpgpu-sim/hbm_pool.{h,cc}`、`hbm_tile.{h,cc}`、`hbm_moe.{h,cc}`、`sym_clock.{h,cc}` 及 `src/gpgpusim_entrypoint.cc`。
- `testbench/` 包含 `01_gemm.cu` ~ `10_shared_tlb.cu` 共 10 个 CUDA 测试用例和一键运行脚本。

### 编译与验证

```bash
cd 2GPU-Shared-HBM
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./setup_environment
make -j "$(nproc)"
./testbench/run.sh 02
```

更多模型细节与用例说明见 [`2GPU-Shared-HBM/README.md`](./2GPU-Shared-HBM/README.md) 与 [`2GPU-Shared-HBM/testbench/README.md`](./2GPU-Shared-HBM/testbench/README.md)。
