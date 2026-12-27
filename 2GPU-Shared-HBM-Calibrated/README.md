# 双 GPU 共享 HBM 内存池仿真（校准 H100 + 页级自适应 L2 目录版）

本目录在 `../2GPU-Shared-HBM/` 的基础上完成了三项核心演进，完整保留多 GPU 共享 HBM 内存池功能的同时，使单卡与多卡性能全面对齐已校准的 H100 微架构模型：

1. **合入已发布 CTA 校准版 H100 补丁与配置**（`configs/SM90_H100/gpgpusim.config` 及 21 个 C++ 源码文件）：
   - 对齐时钟域（`1980:3660:3660:2619`）、Kernel 启动延迟（`1858`）、L1/L2/SMEM/DRAM 延迟、DRAM FR-FCFS 调度深度（`13`）、`cp.async`/TMA 流水线、iSLIP 仲裁、`half.h` 偶舍入以及基于周期的精确 CUDA Event 计时。
2. **修复共享 HBM 池通道飞行队列耦合**（`src/gpgpu-sim/hbm_pool.cc`）：
   - `target.input` 建模的是包含 `dram_latency` 的在途延迟管道，而底层 `dram_t` 内部已严格执行 `gpgpu_frfcfs_dram_sched_queue_size`（`13`）。将 `m_channel_queue_depth` 解耦改为 `m_queue_depth`（默认 `512`，并在 `09_backpressure` 设 `4` 时同步缩小），消除了 `input_full_cycles` 虚假队头拥塞。
3. **新增页级 Owner/Shared 自适应 L2 缓存目录**（`-gpgpu_hbm_pool_page_dir 1`，位于 `hbm_pool.{h,cc}`、`l2cache.{h,cc}`、`gpu-cache.{h,cc}`）：
   - 复用 4 KiB 页粒度记录归属状态（`UNOWNED → PRIVATE(owner) → SHARED`）。
   - **私有页（`PRIVATE`）**：本卡读写走标准本地 L2 Write-Back + Write-Allocate，保住 Split-K 规约与本卡中间结果的 L2 局部性并消除多余共享池流量。
   - **共享页（`SHARED`）**：首次跨 GPU 访问自动降级，O(1) 探测原 Owner L2 中该页的 32 条缓存行并将脏扇区生成真实 32 B `L2_WRBK_ACC` 写回请求注入共享池；后续共享页写穿透至共享池并按行失效其他 GPU L2 副本，共享页读仍可利用本地 L2。
   - 日志输出 `HBM_PAGE_DIR_STATS`（记录总页数、私有命中、降级次数、降级写回扇区数与共享失效次数）。

## 编译与运行

```bash
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./setup_environment
make -j "$(nproc)"
./testbench/run.sh 02
```

开启页级自适应 L2 目录需在 `gpgpusim.config` 中同时配置：

```text
-gpgpu_hbm_pool 1
-gpgpu_hbm_pool_page_dir 1
```

关闭 `-gpgpu_hbm_pool_page_dir 0`（默认）可退回全写绕过模式，便于开展严格消融实验。
