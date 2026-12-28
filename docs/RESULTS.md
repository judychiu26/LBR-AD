# Result tables

All tables are generated from the per-run files in [`results/`](../results/) with `python tools/make_tables.py`
(values in percent; a mean over runs is the mean of the per-run category means, each rounded to two decimals).
Additional results are in [ADDITIONAL_RESULTS.md](ADDITIONAL_RESULTS.md); terms are defined in the
[README](../README.md#terms).

### Real-IAD (mean over three runs; κ = 1%)

κ (kappa): fraction of the highest anomaly-map values averaged into the image score.

| Model | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Ours, uniform 448 | 91.38 | 89.60 | 82.21 | 99.06 | 48.37 | 51.95 | 96.32 |
| Ours, LBR | 91.44 | 89.42 | 82.39 | 99.07 | 59.54 | 59.80 | 97.32 |
| Dinomaly (our reproduction with DINOv3 ViT-B/16; mean of two runs) | 89.06 | 86.34 | 79.75 | 98.78 | 44.61 | 48.85 | 94.39 |

### Real-IAD with κ = 0.1% (mean over the listed runs; pixel metrics do not depend on κ)

| Model | Runs | I-AUROC | I-AP | I-F1 | I-AUROC range |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Uniform 448 | 3 | 92.03 | 90.47 | 83.32 | 91.91-92.23 |
| Uniform 896 | 3 | 92.09 | 90.46 | 83.52 | 91.96-92.17 |
| LBR | 3 | 92.82 | 91.22 | 84.43 | 92.80-92.85 |

### Resolution trade-off on Real-IAD (mean over three runs)

| Model | I-AUROC | P-AP |
|:---:|:---:|:---:|
| Uniform 448 | 91.38 | 48.37 |
| Uniform 896 | 90.50 | 58.78 |
| LBR | 91.44 | 59.54 |

### Resolution study on Real-IAD (one run; shallow = layers 2-5, deep = layers 6-9)

| Model | I-AUROC | P-AP |
|:---:|:---:|:---:|
| Uniform 448 | 91.43 | 48.28 |
| Uniform 672 | 91.02 | 55.13 |
| Uniform 896 | 90.33 | 58.57 |
| Layers 2-5 at 448, 6-9 at 672 | 91.03 | 55.96 |
| Layers 2-5 at 448, 6-9 at 896 | 91.07 | 59.02 |
| Layers 2-5 at 896, 6-9 at 448 | 90.48 | 55.37 |

### Split sweep on Real-IAD (mean over three runs)

k: number of layers, starting from layer 2, that read the 448 view; the other layers read the 896 view.

| k | I-AUROC | P-AP |
|:---:|:---:|:---:|
| k=0 (uniform 896) | 90.50 | 58.78 |
| k=1 | 90.59 | 58.86 |
| k=2 | 90.80 | 59.02 |
| k=3 | 90.96 | 59.29 |
| k=4 | 91.01 | 59.05 |
| k=5 (LBR) | 91.44 | 59.54 |
| k=6 | 91.59 | 58.84 |
| k=7 | 91.63 | 56.84 |
| k=8 (uniform 448) | 91.38 | 48.37 |

### Benchmarks (mean over three runs)

| Dataset | Model | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MVTec AD | Uniform 448 | 99.73 | 99.85 | 99.03 | 98.35 | 71.60 | 70.02 | 95.14 |
| MVTec AD | LBR | 99.69 | 99.87 | 99.08 | 98.54 | 77.12 | 73.41 | 95.67 |
| VisA | Uniform 448 | 98.80 | 98.86 | 96.08 | 98.90 | 55.20 | 57.55 | 95.28 |
| VisA | LBR | 99.03 | 99.09 | 96.55 | 98.92 | 62.70 | 62.33 | 96.12 |
| MPDD | Uniform 448 | 97.80 | 98.68 | 96.77 | 98.98 | 63.51 | 62.82 | 96.58 |
| MPDD | LBR | 97.99 | 98.68 | 97.18 | 98.78 | 68.00 | 65.96 | 96.47 |
| BTAD | Uniform 448 | 96.74 | 98.70 | 96.55 | 98.15 | 73.07 | 67.86 | 80.72 |
| BTAD | LBR | 97.13 | 98.98 | 97.58 | 98.22 | 73.82 | 68.01 | 81.85 |
| MVTec AD 2 | Uniform 448 | 73.38 | 81.78 | 83.35 | 89.97 | 30.78 | 37.12 | 59.01 |
| MVTec AD 2 | LBR | 73.03 | 81.61 | 83.23 | 91.01 | 36.90 | 40.81 | 66.47 |
| Real-IAD Variety | Uniform 448 | 85.85 | 97.33 | 94.42 | 91.85 | 49.76 | 51.17 | 78.87 |
| Real-IAD Variety | LBR | 82.69 | 96.62 | 94.08 | 91.13 | 48.19 | 49.49 | 78.50 |
| ADNet | Uniform 448 | 82.66 | 91.54 | 90.97 | 91.29 | 34.20 | 38.44 | 79.60 |
| ADNet | LBR | 77.67 | 88.76 | 89.64 | 90.44 | 30.77 | 35.63 | 77.99 |
| MANTA-Tiny | Uniform 448 | 90.87 | 82.16 | 77.88 | 92.48 | 44.54 | 47.71 | 84.69 |
| MANTA-Tiny | LBR | 90.40 | 81.72 | 77.45 | 91.76 | 43.97 | 47.22 | 83.78 |

### Real-IAD Variety (mean over runs 1-2)

| Model | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Both views in every layer | 88.02 | 97.75 | 94.73 | 92.36 | 54.73 | 54.73 | 81.06 |
| Uniform 448 | 85.62 | 97.28 | 94.41 | 91.84 | 49.58 | 51.00 | 78.79 |
| Uniform 896 | 82.72 | 96.61 | 94.08 | 90.46 | 45.45 | 47.47 | 78.20 |
| LBR | 82.57 | 96.59 | 94.09 | 91.16 | 48.33 | 49.55 | 78.53 |
| Reversed (layers 2-6 at 896, 7-9 at 448) | 67.50 | 91.97 | 93.50 | 89.56 | 36.11 | 40.07 | 73.63 |

### Decoder controls on Real-IAD (one run)

DLA: differential linear attention. DSR: dual-view stochastic reconstruction (two dropout masks per image). All four models of each column were trained on one RTX 5090.

| Attention / training | Uniform 448 I-AUROC | Uniform 448 P-AP | Uniform 448 AUPRO | LBR I-AUROC | LBR P-AP | LBR AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Linear attention, 1 view | 90.76 | 47.63 | 95.96 | 90.53 | 57.56 | 96.95 |
| Linear attention, DSR | 91.26 | 47.68 | 96.27 | 91.17 | 57.67 | 97.12 |
| DLA, 1 view | 91.46 | 48.70 | 96.27 | 91.49 | 59.62 | 97.38 |
| DLA, DSR | 91.62 | 48.31 | 96.55 | 91.34 | 58.92 | 97.37 |

### Ablations on Real-IAD (mean over three runs)

Mining factor: fraction of the gradient kept for easy tokens in the hard-mined loss. DSR: dual-view stochastic reconstruction.

| Setting | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|
| Default (1 view, mining factor 0.01, batch 8) | 91.38 | 48.37 | 91.44 | 59.54 |
| λ = 0 | 90.85 | 48.51 | 91.26 | 59.40 |
| 1 view, mining factor 0.1 | 91.29 | 48.47 | 91.38 | 58.72 |
| 2 views, mining factor 0.01 | 91.56 | 48.60 | 91.30 | 59.12 |
| 2 views, mining factor 0.1 (DSR) | 91.45 | 48.73 | 91.46 | 59.16 |
| 3 views, mining factor 0.1 | 91.44 | 48.61 | 91.36 | 58.95 |
| Batch 16 | 91.49 | 48.52 | 91.51 | 58.97 |
| Dinomaly recipe (batch 16, AMSGrad, factor 0.1) | 91.44 | 48.44 | 91.56 | 58.57 |
| 2 views, mining factor 0.1 (DSR), batch 4 | -- | -- | 91.23 | 59.32 |

### Exploratory controls on Real-IAD (one run)

| Setting | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|
| Default (run 1) | 91.43 | 48.28 | 91.46 | 59.44 |
| Learned λ gate | 91.28 | 48.15 | 91.60 | 59.07 |
| CLC: average before LayerNorm | 91.17 | 48.62 | 91.18 | 58.70 |
| CLC: no LayerNorm | 90.54 | 48.29 | 73.34 | 39.34 |
| Targets: layers 2-6 / 7-9 | -- | -- | 90.77 | 59.26 |
| Layers 2-3 at 448, 4-5 at 672, 6-9 at 896 | -- | -- | 90.68 | 59.23 |
| Layers 2-5 at 448, 6-9 at 896 | -- | -- | 91.07 | 59.02 |

### Attention-mechanism controls for LBR on Real-IAD (mean over three runs unless noted)

| Setting | I-AUROC | P-AP |
|:---:|:---:|:---:|
| DLA (LBR) | 91.44 | 59.54 |
| Context includes the token itself | 91.46 | 59.53 |
| All query/key channels for context | 91.50 | 59.14 |
| No per-head RMSNorm | 91.45 | 58.75 |
| Linear attention + per-head RMSNorm | 91.46 | 59.36 |
| Self branch replaced by v_i (two runs) | 91.47 | 59.66 |
| No self subtraction (two runs) | 91.15 | 59.10 |

### Comparison with HiAD

| Method | MVTec AD I-AUROC | MVTec AD P-AP | VisA I-AUROC | VisA P-AP | MPDD I-AUROC | MPDD P-AP | BTAD I-AUROC | BTAD P-AP |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| HiAD + Dinomaly | 99.02 | 71.84 | 97.95 | 53.63 | 91.67 | 50.49 | 96.45 | 70.50 |
| HiAD + INP-Former | 94.70 | 62.38 | 89.81 | 43.27 | 86.52 | 39.74 | 95.55 | 70.58 |
| Ours, uniform 448 | 99.73 | 71.60 | 98.80 | 55.20 | 97.80 | 63.51 | 96.74 | 73.07 |
| Ours, LBR | 99.69 | 77.12 | 99.03 | 62.70 | 97.99 | 68.00 | 97.13 | 73.82 |

### Comparison with HiAD on Real-IAD (HiAD + INP-Former not run)

| Method | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| HiAD + Dinomaly (one run) | 81.34 | 77.27 | 73.25 | 97.98 | 35.24 | 40.56 | 91.00 |
| Ours, LBR | 91.44 | 89.42 | 82.39 | 99.07 | 59.54 | 59.80 | 97.32 |

### Split chosen on 15 validation categories, reported on the 15 test categories (latency budget 1.5 x uniform 896)

k: number of layers, starting from layer 2, that read the 448 view (k = 5 is LBR). Q: recall (%) of defects covering at most one 448-grid token at a 1% false-positive rate. δ: largest allowed drop of Q below uniform 448 (points); inf = no constraint.

| Run | δ (points) | k chosen | P-AP | P-AP k=5 | P-AP 448 | P-AP 896 | Q | Q k=5 | Q 448 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0 | 8 | 46.22 | 58.09 | 46.22 | 57.68 | 15.8 | 11.7 | 15.8 |
| 1 | 1 | 8 | 46.22 | 58.09 | 46.22 | 57.68 | 15.8 | 11.7 | 15.8 |
| 1 | 2 | 8 | 46.22 | 58.09 | 46.22 | 57.68 | 15.8 | 11.7 | 15.8 |
| 1 | 5 | 7 | 55.02 | 58.09 | 46.22 | 57.68 | 13.7 | 11.7 | 15.8 |
| 1 | inf | 3 | 58.51 | 58.09 | 46.22 | 57.68 | 11.9 | 11.7 | 15.8 |
| 2 | 0 | 8 | 46.56 | 58.10 | 46.56 | 57.54 | 15.8 | 11.5 | 15.8 |
| 2 | 1 | 8 | 46.56 | 58.10 | 46.56 | 57.54 | 15.8 | 11.5 | 15.8 |
| 2 | 2 | 6 | 57.21 | 58.10 | 46.56 | 57.54 | 12.4 | 11.5 | 15.8 |
| 2 | 5 | 5 | 58.10 | 58.10 | 46.56 | 57.54 | 11.5 | 11.5 | 15.8 |
| 2 | inf | 5 | 58.10 | 58.10 | 46.56 | 57.54 | 11.5 | 11.5 | 15.8 |
| 3 | 0 | 8 | 46.03 | 58.51 | 46.03 | 58.09 | 15.2 | 12.2 | 15.2 |
| 3 | 1 | 8 | 46.03 | 58.51 | 46.03 | 58.09 | 15.2 | 12.2 | 15.2 |
| 3 | 2 | 6 | 57.86 | 58.51 | 46.03 | 58.09 | 13.6 | 12.2 | 15.2 |
| 3 | 5 | 5 | 58.51 | 58.51 | 46.03 | 58.09 | 12.2 | 12.2 | 15.2 |
| 3 | inf | 5 | 58.51 | 58.51 | 46.03 | 58.09 | 12.2 | 12.2 | 15.2 |

### Split chosen by P-AP on one half of the categories (1,000 random halvings; k = layers at 448)

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| chosen (%) | 0.9 | 0.5 | 0.2 | 8.8 | 0.0 | 89.6 | 0.0 | 0.0 | 0.0 |

### ADNet nested subsets, all categories of each subset (one run)

| Chain | Categories | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 47 | 91.57 | 46.00 | 91.62 | 49.97 |
| 1 | 95 | 87.43 | 43.85 | 87.34 | 46.26 |
| 1 | 190 | 86.13 | 40.76 | 84.90 | 43.10 |
| 2 | 47 | 87.98 | 44.06 | 88.00 | 48.13 |
| 2 | 95 | 88.20 | 45.40 | 88.69 | 49.00 |
| 2 | 190 | 84.91 | 37.06 | 84.58 | 40.02 |

### ADNet nested subsets: mean over the 47 core categories of each chain (subset models: one run; 380 categories: mean over three runs)

| Chain | Training categories | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 47 | 91.57 | 46.00 | 91.62 | 49.97 |
| 1 | 95 | 90.34 | 43.87 | 90.33 | 46.39 |
| 1 | 190 | 89.79 | 40.61 | 87.70 | 42.72 |
| 1 | 380 | 84.51 | 34.56 | 79.35 | 30.43 |
| 2 | 47 | 87.98 | 44.06 | 88.00 | 48.13 |
| 2 | 95 | 86.81 | 42.90 | 87.36 | 46.95 |
| 2 | 190 | 84.50 | 38.15 | 83.95 | 41.53 |
| 2 | 380 | 81.21 | 33.96 | 76.82 | 32.29 |
