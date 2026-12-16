# Lab 09

## 1. Goal
The goal of this lab was to design and execute a controlled CPU benchmarking protocol for a Fashion-MNIST CNN, analyze latency percentiles, batch and thread scaling, classify workloads using a roofline-style experiment, estimate energy and carbon footprint with CodeCarbon, and perform a statistically honest comparison between PyTorch and ONNX Runtime.

## 2. Method

### Benchmark Protocol (Task 1)
Before collecting measurements, we defined a strict benchmarking protocol:
- **Workload:** Single-sample forward pass (`1 x 1 x 28 x 28`, FP32) on `FashionCNN`.
- **Metrics:** Latency percentiles (`p50`, `p95`, `p99` in ms) and throughput (`samples/sec`).
- **Repetitions & Warm-up:** 10 warm-up iterations discarded before 100 timed repetitions (`time.perf_counter()`), fixed random seed `42`.
- **Hardware & Controlled Conditions:** Intel x86_64 CPU (16 physical cores / 22 logical cores, 31.5 GB RAM, Windows), laptop plugged into AC power, background apps closed, deterministic input tensor, and explicit `torch.set_num_threads()` control.

We then measured batch scaling across `[1, 2, 4, 8, 16, 32, 64, 128]`, CPU thread scaling across `[1, 2, 4, 8, 22]` at `BS=64`, ran roofline microbenchmarks comparing dense matrix multiplication (`2 * n^3 / time`) against element-wise addition (`3 * 4 * N / time`), tracked 2 epochs of training and 10,000-sample inference using `CodeCarbon` (`POL` grid), and ran 5 independent 100-iteration runs comparing PyTorch against ONNX Runtime.

## 3. Results

### Task 2: Single-Sample Latency & Cold-Start Effects
| Metric | Value |
| :--- | :---: |
| First Cold Call | 4.6342 ms |
| Warm-up Mean (first 10 calls) | 3.5686 ms |
| Cold-to-p50 Ratio | 1.71x |
| Median Latency (`p50`) | 2.7116 ms |
| Tail Latency (`p95`) | 3.3590 ms |
| Tail Latency (`p99`) | 3.6747 ms |
| Mean ± Std | 2.8082 ± 0.3148 ms |
| Single-Sample Throughput (`p50`) | 368.8 samples/s |

**Cold-start effect:** The very first inference call took `4.6342 ms`—**1.71x slower** than the steady-state `p50` (`2.7116 ms`)—due to one-time thread-pool initialization, dynamic kernel selection, and cold CPU caches.

### Task 3: Batch Size Throughput Scaling
| Batch Size | Batch `p50` (ms) | Per-Sample Latency (ms) | Throughput (samples/s) | Gain vs. Prev Batch |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 2.5664 | 2.5664 | 389.6 | — |
| 2 | 3.5909 | 1.7954 | 557.0 | +43.0% |
| 4 | 4.9036 | 1.2259 | 815.7 | +46.4% |
| 8 | 7.2954 | 0.9119 | 1096.6 | +34.4% |
| 16 | 8.3661 | 0.5229 | 1912.5 | +74.4% |
| 32 | 13.8639 | 0.4332 | 2308.2 | +20.7% |
| 64 | 25.1032 | 0.3922 | 2549.5 | +10.5% |
| 128 | 49.0628 | 0.3833 | 2608.9 | +2.3% |

**Saturation point:** Throughput scales strongly up to `BS=32` (`2308.2 samples/s`) and effectively **stops improving at `BS=64` to `BS=128`**, where moving from 64 to 128 yields only a **+2.3%** gain (`2549.5` vs. `2608.9 samples/s`) while nearly doubling batch latency (`25.10 ms` to `49.06 ms`).

### Task 4: CPU Thread Scaling (`Batch Size = 64`)
| Threads | `p50` Latency (ms) | Achieved Speedup | Ideal Linear Speedup | Parallel Efficiency |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 111.8724 | 1.00x |