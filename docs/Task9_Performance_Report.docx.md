# Task 9 Performance Profiling and Optimization

We profiled ResNet-50 training on Places365 across the four USC CARC configurations used in Task 8\. Automatic mixed precision (AMP) roughly doubled throughput on every configuration. Switching the AMP model and inputs to channels-last memory layout added another 47–49%. Together, the changes tripled throughput while keeping validation top-1 accuracy within 0.06 percentage points of the FP32 baseline at every GPU count.

**Throughput and validation accuracy**

Each cell gives training images per second, followed by validation top-1 accuracy. Each run processed 262,144 training examples with 256 images per V100. We evaluated all 90,170 validation images in FP32 and measured throughput outside the profiler window.

| GPUs / nodes | FP32 baseline | FP16 AMP | AMP \+ channels-last |
| :---- | :---- | :---- | :---- |
| **1 / 1** | 351.2 / 48.53% | 739.4 / 48.54% | 1,104.4 / 48.48% |
| **2 / 1** | 693.0 / 48.47% | 1,430.7 / 48.40% | 2,128.1 / 48.42% |
| **4 / 2** | 1,381.1 / 48.17% | 2,840.3 / 48.15% | 4,207.3 / 48.17% |
| **8 / 4** | 2,765.3 / 47.66% | 5,678.1 / 47.64% | 8,367.3 / 47.60% |

**What limited training speed**

On one V100, an FP32 step took 728.8 ms. The GPU was busy 99.9% of the time, the training thread waited 0.19 ms per step for data, and host-to-device copies took 14.65 ms. These measurements point to model computation as the main bottleneck. AMP cut step time to 346.2 ms, and channels-last reduced it to 231.8 ms. Across four profiled steps, channels-last cut convolution backward time from 400 to 248 ms and batch normalization backward time from 290 to 144 ms.

**Scaling and accuracy**

The optimized eight-GPU run reached 8,367 images/s, or 7.58 times the one-GPU rate (95% parallel efficiency). Step time rose by 13.0 ms. NCCL communication kernels averaged 34.8 ms per traced step per GPU and could overlap backpropagation, so their full duration cannot be counted as added training time.

At eight GPUs, the two optimizations moved top-1 accuracy from 47.66% to 47.60% and top-5 from 79.86% to 79.84%. Compare accuracy within each GPU count. The same image budget yielded 1,024 updates on one GPU and 128 on eight, with a higher learning rate on eight GPUs. One short run per setting supports a conclusion about early validation accuracy only.