# Lab 08

## 1. Goal
The goal of this lab was to explore post-training quantization, export the model to ONNX for fast inference, and compare combined compression strategies for different deployment targets.

## 2. Method
We trained a baseline CNN (`TeacherCNN`, 390,858 parameters) on Fashion-MNIST for 4 epochs (`Adam`, `lr=2e-3`, `CosineAnnealingLR`, `seed=42`). First, we manually quantized `fc1.weight` (`[256, 1152]`) to 8, 4, and 2 bits using symmetric scaling (`scale = max(|W|) / qmax`, `zero_point = 0`) and compared per-tensor vs. per-channel MSE. Second, we applied PyTorch dynamic and static INT8 quantization using the `fbgemm` backend (x86_64 CPU), fusing `Conv2d + BatchNorm2d + ReLU` layers and calibrating static observers on 500 random training images. Third, we exported the model to ONNX (`opset=17`), verified numerical equivalence within `1e-4`, and measured ONNX Runtime latency. Finally, we combined 75% global pruning and knowledge distillation (`StudentCNN`, `T=4.0`, `alpha=0.5`) with static INT8 quantization.

## 3. Results

### Task 1: Manual Tensor Quantization (`fc1.weight`, shape `[256, 1152]`)
| Bit Width | Per-Tensor MSE | Per-Channel MSE | MSE Reduction (Per-Channel) |
| :---: | :---: | :---: | :---: |
| 8-bit | 9.00e-08 | 3.00e-08 | 2.80x |
| 4-bit | 2.82e-05 | 1.01e-05 | 2.78x |
| 2-bit | 5.53e-04 | 3.86e-04 | 1.43x |

Per-channel quantization assigns a separate scale to each output neuron/channel, preventing a single outlier weight in one channel from stretching the quantization grid for all other channels.

### Tasks 2 & 3: Post-Training Quantization (`backend = fbgemm`)
| Model Variant | Test Accuracy | Size (KB) | CPU Latency `BS=1` (ms) |
| :--- | :---: | :---: | :---: |
| Baseline (FP32) | 92.13% | 1535.7 | 1.886 |
| Dynamic Quant (INT8 Linear) | 92.14% | 665.6 | 2.244 |
| Static Quant (INT8, 500 calib samples) | 92.16% | 399.8 | 1.489 |

**Why the calibration subset must represent real data:** Static quantization determines activation `scale` and `zero_point` ranges from the calibration pass. If the 500 samples miss certain classes, brightness levels, or feature activations, real inputs will either get clipped at the bounds or suffer coarse rounding, hurting test accuracy.

### Task 4: ONNX Export & ONNX Runtime Benchmark
| Runtime | File Size (KB) | Max Abs Diff vs. PyTorch | Within `1e-4`? | Latency `BS=1` (ms) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 1535.7 | — | — | 1.886 |
| ONNX Runtime (CPU) | 1527.0 | 2.38e-06 | Yes | **0.244 (7.7x faster)** |

### Task 5: Combined Compression Comparison
| Variant | Test Accuracy | Size (KB) | Latency `BS=1` (ms) |
| :--- | :---: | :---: | :---: |
| Baseline (FP32) | 92.13% | 1535.7 | 1.886 |
| Pruned (75%) | 91.90% | 1535.6 | 1.685 |
| Distilled (FP32) | 90.53% | 393.4 | 1.305 |
| Dynamic Quant | 92.14% | 665.6 | 2.244 |
| Static Quant | 92.16% | 399.8 | 1.489 |
| Pruned + Quant | 91.85% | 399.8 | 1.416 |
| Distilled + Quant | 90.50% | **110.2** | 1.472 |

### Deployment Selection by Target Platform
- **Cloud:** `Baseline (FP32)` exported to **ONNX Runtime** (`92.13%` accuracy, `0.244 ms` latency) — cloud servers have plenty of memory/compute, so maximum accuracy and high-throughput graph optimizations matter most.
- **Edge (e.g., Jetson / Industrial Gateway):** `Static Quant` (`92.16%` accuracy, `399.8 KB`, `1.489 ms`) — cuts memory footprint by 3.8x and speeds up INT8 execution with zero accuracy drop.
- **Mobile (iOS / Android):** `Pruned + Quant` or `Static Quant` (`~92%` accuracy, `~400 KB`) — compact app bundle size and fast integer ops (`qnnpack` on ARM) preserve battery life while keeping top accuracy.
- **TinyML (Microcontrollers, <256 KB SRAM):** `Distilled + Quant` (`90.50%` accuracy, **110.2 KB**) — the only variant small enough to fit inside strict microcontroller flash/SRAM limits while keeping >90% accuracy.


## 4. Three conclusions
1. Manual quantization showed that 8-bit symmetric quantization introduces almost zero error (`MSE = 3e-8` per-channel), while 2-bit quantization increases error by over four orders of magnitude; per-channel scaling consistently cut MSE by up to 2.8x compared to per-tensor scaling.
2. Static INT8 quantization on `fbgemm` reduced model size by 3.8x (`1535.7 KB` to `399.8 KB`) and improved PyTorch latency (`1.489 ms` vs. `1.886 ms`) without losing accuracy (`92.16%`), whereas dynamic quantization was slightly slower at `BS=1` (`2.244 ms`) because conv layers remained in FP32 and activations had to be quantized on the fly.
3. Exporting to ONNX Runtime delivered the biggest single-batch speedup (`0.244 ms`, 7.7x faster than PyTorch) with numerical agreement within `2.38e-06`, while combining distillation and static quantization compressed the network to `110.2 KB` (13.9x smaller) for TinyML deployment.