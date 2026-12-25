# 双 GPU 共享 HBM 仿真

测试使用 CUDA 12.8、SM90 H100 配置和 CPU CBLAS。运行环境需要 GNU Make、G++、BLAS 开发库、Gnuplot 及仓库原有的编译依赖。所有 CUDA 用例都在模拟器上运行。

```bash
export CUDA_INSTALL_PATH=/usr/local/cuda
source setup_environment
make -j 16
testbench/run.sh
```

可用 `testbench/run.sh 02 06 09` 运行指定用例，也可用 `TESTBENCH_PARALLEL=1 testbench/run.sh` 并行启动各组实验。原始日志位于 `testbench/build/<用例>-<配置>/simulation.log`，可用 `TESTBENCH_BUILD_DIR` 指定运行目录。完整运行会检查 CUDA 输出、响应是否全部送达，以及部分用例的 HBM 计数。它会生成 [结果汇总](results/summary.csv)、[带宽数据](results/bandwidth.csv)和[带宽图](results/bandwidth.svg)。执行 01 时可以通过 `FLASHGPU_BASELINE_LIB` 指定原始版本的运行库目录。默认使用当前构建的单 GPU 模式。

## 配置与模型

在已有的 SM90 H100 配置中加入以下选项即可启用共享池。

```text
-gpgpu_hbm_pool 1
-gpgpu_hbm_pool_bw_tbps 5
-gpgpu_hbm_pool_queue_depth 512
-gpgpu_hbm_pool_packet_bytes 128
```

- `cudaGetDeviceCount` 返回 2。Host 用 `cudaSetDevice` 选择 GPU，用各自的 CUDA stream 提交可并行执行的 kernel。两块 GPU 使用同一全局分配器，因此任一 GPU 都可以用同一个 device pointer 访问该数据。
- 两块 GPU 各自使用 H100 配置中的 SM、L1、L2 slice 和片上互连。一份 `sym_clock` 产生 CORE、L2、DRAM、ICNT 时钟边沿。L2 请求队列以轮转方式汇入共享入口，响应带着源 GPU 和源 L2 slice 返回。共享入口、出口和 channel 延迟队列有背压。
- 共享 TLB 使用 4 KiB 页和 4096 个直接映射条目。NoC 路由、L2 lookup 和 fill 使用 GPU 侧地址。Pool 在接收 L2 出队请求时转换地址，命中和缺失都立即解析。默认 16 个 HBM stack 的配置使用 IPOLY 置换选择 stack，同一页的 128 B 行在该 stack 的 16 个 channel 间交织。
- 互连按 ICNT 周期限流，两个方向各有一份预算。在 1.7 GHz、128 B/包下，5 TB/s 平均每拍 22.98 包，4 TB/s 平均每拍 18.38 包。小数预算滚存，空闲时不积攒整包额度。128 B 是链路计费粒度，DRAM 仍按请求实际大小和原有时序处理。
- 功能数据使用原有 PTX 存储模型的共享后端。全局 store 到达 L2 后直接入池队列，读请求可以命中私有 L2。跨 GPU 的访问顺序由 Host 同步或 stream 约束明确，当前不模拟缓存一致性、页表遍历或 TLB miss 延时。共享池模式使用独立 CUDA 仿真、local crossbar 与详细 DRAM 模型。功耗和传统 L2 flush 需关闭。
- 测试统一关闭 memcpy 预热 L2，以冷缓存比较内核访存。H2D/D2H 的功能拷贝不计入 kernel 周期。吞吐测试的分母是从首个 kernel 提交到最后一个请求完成的全局核心周期，分子是两块 GPU 合计读入的有效字节数。

## CUDA 测试

| 用例 | 验证内容 |
|---|---|
| 01 | 16×4096×4096 矩阵乘。相同 CUDA 二进制在原版和共享池模式下执行，并与 CPU GEMM 比较 |
| 02 | GPU 0 在 HBM 池写入 256 KiB，GPU 1 使用同一设备指针读取并逐项检查 |
| 03 | B 按列切分、D 按行切分，两块 GPU 各算一份 E 的部分和，再由 GPU 0 汇总，与 CPU `(AB)D` 逐项比较 |
| 04 | 两块 GPU 从互不依赖的缓冲区独立发出读请求，比较 5 和 4 TB/s，检查读取校验和 |
| 05 | 同一 GPU 重读相同数据，检查第二次是否命中 L2 |
| 06 | 以 64 KiB 为步长读取，验证 IPOLY 将同一 VPN 低位模式打散到 16 个 HBM |
| 07 | 双卡同时读取对方分配的独立数据，逐项检查响应路由 |
| 08 | 双卡并发写入同一缓冲区的两个不相交区间 |
| 09 | 将池的出入口队列缩到 4 项，验证双卡背压下仍能收齐响应 |
| 10 | 双卡先后访问相同的 256 个输入页，验证 GPU 1 复用共享 TLB 的页转换 |

03 保留完整尺寸与 CPU BLAS 参考。默认输入中，B 每列一个非零值，D 的每个行分片每列一个非零值，以缩短逐周期仿真时间。使用 `TESTBENCH_DENSE_TP=1 testbench/run.sh 03` 可运行同尺寸的稠密版本。

## 实测结果

10 个 CUDA 用例共 12 次性能仿真均通过。GPU 0 写入的 256 KiB 由 GPU 1 逐项读回。TP 的结构化用例完成 5 个 kernel，两块 GPU 的乘法执行区间重叠，总计 **26,617** 个核心周期，65,536 个元素与 CPU `(AB)D` 对照的最大绝对误差为 0。稠密版本也通过了功能仿真的数值对照。

矩阵乘对照组使用修改前的 `6464b46` 构建。两组运行同一份 CUDA 二进制，比较 `gpu_sim_cycle`。原版为 **214,822** 周期，共享池 5 TB/s 为 **218,844** 周期，增加 **1.87%**。两次都通过 65,536 个元素的 CPU 对照，最大绝对误差为 0。

带宽用例每块 GPU 从自己的冷缓冲区读取 4 MiB，GPU 间没有数据依赖。两组都通过校验和检查，池统计显示每组共读取 8 MiB。表中的周期包含模拟内核启动延迟。

| 共享链路 | 双 GPU 核心周期 | 双 GPU 有效读取吞吐 |
|---|---:|---:|
| 5 TB/s | 18,124 | 694.268 GB/s |
| 4 TB/s | 20,665 | 608.900 GB/s |

链路带宽从 5 TB/s 降至 4 TB/s 时，该负载的有效读取吞吐下降 **12.30%**。入口受带宽限制的拍数从 11,071 增至 14,089。
