# Lab 07

## 1. Goal
The goal of this lab was to compress a Fashion-MNIST CNN using pruning and knowledge distillation, and compare how model size, accuracy, and real CPU inference speed change across these methods.

## 2. Method
We trained an oversized teacher CNN on Fashion-MNIST for 6 epochs (`Adam`, `lr=1e-3`, `CosineAnnealingLR`). Then we applied magnitude pruning at sparsity levels `[0, 0.25, 0.5, 0.75, 0.9, 0.95]` (both globally and per layer) and structured L2 filter pruning at `[10%, 25%, 50%]`, fine-tuning each pruned model for 3 epochs with fixed masks. We also compared dense vs. sparse file sizes and measured CPU latency (`batch_size=1`). Finally, we trained a smaller student CNN with and without knowledge distillation (`T=4.0`, `alpha=0.5`) and summarized the trade-offs across the four efficiency pillars.

## 3. Results

### Baseline Teacher (~1M params)
- Parameters: 963,210
- Test Accuracy: 93.13%
- Dense Size: 3773.1 KB
- CPU Latency (`BS=1`): 3.298 ms

### Unstructured Pruning (After 3-Epoch Fine-Tuning)
| Sparsity | Global Acc | Layer-wise Acc | Dense Size (KB) | Sparse COO Size (KB) | Latency `BS=1` (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 93.13% | 93.13% | 3773.1 | 24568.4 | 3.298 |
| 0.25 | 92.46% | 92.46% | 3773.0 | 18839.4 | 3.291 |
| 0.50 | 92.56% | 92.46% | 3773.0 | 13099.9 | 3.285 |
| 0.75 | 92.53% | 92.37% | 3773.0 | 7079.0 | 3.227 |
| 0.90 | 92.85% | 89.75% | 3773.0 | 2970.6 | 3.332 |
| 0.95 | 92.29% | 70.25% | 3773.0 | 1526.8 | 3.747 |

### Structured L2 Filter Pruning
| Filter Sparsity | Acc After FT | Masked Size (KB) | Slim Size (KB) | Masked Latency (ms) | Slim Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 93.13% | 3773.1 | 3773.1 | 3.298 | 3.298 |
| 10% | 92.23% | 3773.1 | 3262.3 | 3.240 | 3.061 |
| 25% | 92.31% | 3773.1 | 2564.3 | 3.238 | 2.782 |
| 50% | 91.84% | 3773.1 | 1535.6 | 3.224 | 2.234 |

**Why unstructured sparsity does not speed up CPU inference:** Standard CPU kernels expect dense, contiguous arrays. Zeroing out random weights leaves the tensor dimensions unchanged, so the CPU still multiplies by zeros, while sparse formats add index-lookup overhead.

### Knowledge Distillation (`T=4`, `alpha=0.5`)
| Model | Parameters | Size (KB) | Latency `BS=1` (ms) | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Teacher (Baseline) | 963,210 | 3773.1 | 3.298 | 93.13% |
| Student (No Teacher) | 98,666 | 393.3 | 0.828 | 91.66% |
| Student (Distilled) | 98,666 | 393.3 | 0.828 | 91.79% |

### Efficiency Pillars Summary
| Pillar | Baseline Teacher | Global Pruned (90%) | Structured Pruned (50%) | Distilled Student |
| :--- | :---: | :---: | :---: | :---: |
| **Data** | 28x28 images, hard labels | 28x28 images, hard labels | 28x28 images, hard labels | 28x28 images + teacher soft logits |
| **Model** | 963k params (3773 KB) | ~98k non-zero (2971 KB COO) | 779k non-zero (1536 KB slim) | **99k params (393 KB)** |
| **Compute** | 29.95M MACs / 3.30 ms | 6.39M MACs / 3.33 ms | 15.27M MACs / 2.23 ms | **1.99M MACs / 0.83 ms** |
| **Energy** | High (baseline) | Similar to baseline (same dense ops) | Lower (1.48x faster execution) | **Lowest (~4x faster, 15x fewer MACs)** |
| **Accuracy** | 93.13% | 92.85% | 91.84% | 91.79% |

## 4. Three conclusions
1. Global pruning kept accuracy high up to 90% sparsity, and sparse COO storage only became smaller than the dense file above ~85% sparsity because storing coordinates takes extra space.
2. Unstructured pruning cut non-zero MACs almost 5x at 90% sparsity without speeding up CPU latency, while physically removing 50% of filters in structured pruning gave a real speedup down to 2.23 ms.
3. Knowledge distillation trained a ~10x smaller student model to 91.79% accuracy while making inference nearly 4x faster.