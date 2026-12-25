# 双 GPU 共享 HBM 仿真

本项目从 FlashGPU_Sim_Baseline 提取，包含 FlashGPU-Sim 模拟器、SM90 H100 配置和 10 个 CUDA 用例。两个模拟 GPU 各自保留 SM、L1、L2 和片上互连，通过共享 HBM 池访问同一全局地址空间。GPU 0 分配的设备指针可以直接交给 GPU 1 使用。

## 编译和运行

在 Linux 上准备 CUDA Toolkit 12.8、GCC/G++ 13、GNU Make、Flex、Bison、zlib 和 BLAS 开发库。完整测试汇总还需要 Python 3 和 Gnuplot。以下命令在项目根目录的 Bash 中运行。

```bash
export CUDA_INSTALL_PATH=/usr/local/cuda
source ./setup_environment
make -j16
./testbench/run.sh 02
```

用例 02 让 GPU 0 写入 256 KiB 数据并同步，再让 GPU 1 通过同一设备指针读取，最后逐项校验。成功时终端输出 `PASS 02_cross_gpu-5tb`。仿真日志位于 `testbench/build/02_cross_gpu-5tb/simulation.log`。

运行 `./testbench/run.sh` 可执行全部用例并在 `testbench/results/` 生成汇总。构建产物、日志和生成的结果不随源码分发。

## 模型和配置

测试脚本将 `configs/SM90_H100/` 复制到各用例的运行目录，并为共享池用例开启 `-gpgpu_hbm_pool 1`。共享池默认使用 2 个 GPU、16 个 HBM 栈、256 个通道、5 TB/s 链路和 32 B 计费粒度。`-gpgpu_hbm_pool_gpus` 可调整设备数量，双卡用例要求该值为 2。

模型不模拟跨 GPU 缓存一致性、页表遍历或 TLB 缺失延迟。跨卡数据依赖应通过主机同步或流依赖明确指定。

- [GPU 创建与共享池挂载](src/gpgpusim_entrypoint.cc)
- [HBM 池接口](src/gpgpu-sim/hbm_pool.h)和[实现](src/gpgpu-sim/hbm_pool.cc)
- [配置项注册](src/gpgpu-sim/gpu-sim.cc)
- [跨 GPU 读写示例](testbench/02_cross_gpu.cu)和[测试说明](testbench/README.md)
- [版权声明](COPYRIGHT)
