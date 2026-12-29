# Rethinking Spatial Resolution in Multi-Category Anomaly Detection: A Layer-Wise Bi-Resolution Reconstruction Approach

Code and per-run results for the paper above, which introduces Layer-wise Bi-resolution Reconstruction (LBR).

**Key result.** On Real-IAD (30 categories, mean over three runs), LBR raises pixel-level AP (P-AP) from 48.37 to 59.54 compared with the same model with all layers at 448, while image-level AUROC (I-AUROC) stays nearly unchanged (91.38 to 91.44).

<img src="docs/figures/architecture.png" alt="Overview of LBR" width="760">

*Overview of LBR. Blue: features from the 448 view; orange: features from the 896 view. The target T<sub>2</sub> averages layer 6 (448 view) and layers 7-9 (896 view). The bottleneck receives only the average Z&#772; of the eight calibrated layers; T<sub>1</sub> and T<sub>2</sub> are used only in the loss and the anomaly map.*

A frozen DINOv3 ViT-B/16 encoder reads the same center crop at two resolutions. Layers 2-6 take their features from the 448 view and layers 7-9 from the 896 view; the 448 features are bilinearly resampled to the 56 x 56 token grid of the 896 view. After class-token recentering and a frozen per-layer LayerNorm (CLC), one reconstruction network (dropout bottleneck and eight blocks of differential linear attention, DLA) is trained on normal images of all categories of a dataset. Anomaly maps are the cosine distance between the encoder features and their reconstruction. With every layer at the same resolution, the same code gives the single-resolution baseline (uniform 448).

**Contents:** [Main results](#main-results) · [Additional results](#additional-results) · [More result tables](#more-result-tables) · [Limitations](#limitations) · [Terms](#terms) · [Repository layout](#repository-layout) · [Setup](#setup) · [Training](#training) · [Evaluation](#evaluation) · [Reproducing the tables](#reproducing-the-tables) · [License](#license)

## Main results

<!-- BEGIN GENERATED RESULTS -->
All values are percentages; every result table is computed from the per-run files in [`results/`](results/). The main tables are followed by the additional results and by the remaining tables, grouped further down (the same content is in [`docs/ADDITIONAL_RESULTS.md`](docs/ADDITIONAL_RESULTS.md) and [`docs/RESULTS.md`](docs/RESULTS.md)).

### Real-IAD (mean over three runs; κ = 1%)

κ (kappa): fraction of the highest anomaly-map values averaged into the image score.

| Model | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Ours, uniform 448 | 91.38 | 89.60 | 82.21 | 99.06 | 48.37 | 51.95 | 96.32 |
| Ours, LBR | 91.44 | 89.42 | 82.39 | 99.07 | 59.54 | 59.80 | 97.32 |
| Dinomaly (our reproduction with DINOv3 ViT-B/16; mean of two runs) | 89.06 | 86.34 | 79.75 | 98.78 | 44.61 | 48.85 | 94.39 |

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

### Additional results

This section provides additional results, ordered by the section of the paper they relate to. Every table comes from a file in
[`results/`](results/) (listed after each item). Values are in percent with two decimals unless noted; "runs" are
independent training runs. Model names and abbreviations are defined in the [Terms](#terms): uniform 448
and uniform 896 read all layers at one resolution; LBR reads layers 2-6 at 448 and layers 7-9 at 896.

| Result | Section of the paper |
|:---|:---:|
| [DLA self weight](#dla-self-weight-sec-iii-f) | Sec. III-F |
| [Real-IAD Variety: labels of the maskless test images](#real-iad-variety-labels-of-the-maskless-test-images-sec-iv-a) | Sec. IV-A |
| [Real-IAD: small defects with thresholds calibrated on held-out normals](#real-iad-small-defects-with-thresholds-calibrated-on-held-out-normals-sec-iv-b) | Sec. IV-B |
| [Frozen-feature probe on a common grid](#frozen-feature-probe-on-a-common-grid-sec-iv-c1) | Sec. IV-C1 |
| [Training-free probe with capped reference tokens](#training-free-probe-with-capped-reference-tokens-sec-iv-c1) | Sec. IV-C1 |
| [Training-free assignment search with DINOv3](#training-free-assignment-search-with-dinov3-sec-iv-c2) | Sec. IV-C2 |
| [Training-free probe with DINOv2](#training-free-probe-with-dinov2-sec-iv-c2) | Sec. IV-C2 |
| [Small-defect loss and rescue from 448 to 896](#small-defect-loss-and-rescue-from-448-to-896-sec-iv-c3) | Sec. IV-C3 |
| [Decoder controls](#decoder-controls-sec-iv-e4) | Sec. IV-E4 |
| [Real-IAD controls, two or three runs each](#real-iad-controls-two-or-three-runs-each-sec-iv-c4-and-iv-e5-i-auroc--p-ap) | Sec. IV-C4 and IV-E5 |
| [Information-presence test](#information-presence-test-sec-iv-c5) | Sec. IV-C5 |
| [Real-IAD: object-level paired intervals](#real-iad-object-level-paired-intervals-sec-iv-d) | Sec. IV-D |
| [Further benchmark controls and nested ADNet subsets](#further-benchmark-controls-and-nested-adnet-subsets-sec-iv-d-two-runs-unless-noted) | Sec. IV-D |
| [Split sweep](#split-sweep-sec-iv-e2) | Sec. IV-E2 |
| [HomoAD reproduction](#homoad-reproduction-sec-iv-e5-448-common-evaluator-two-runs-i-auroc--p-ap) | Sec. IV-E5 |
| [Inference cost](#inference-cost-sec-iv-h) | Sec. IV-H |
| [Retrospective validation-based choice of the split](#retrospective-validation-based-choice-of-the-split-sec-v-a) | Sec. V-A |

#### DLA self weight (Sec. III-F)

On 600 Real-IAD test images (20 per category) of three trained LBR models, the self weight w_i is at least 18.2
in every head of all eight DLA blocks (head medians 27.4-35.1), so the relative deviation eps/(w_i+eps) stays below
6e-8. Files: [`results/analysis/dla_self_weight/`](results/analysis/dla_self_weight/).

#### Real-IAD Variety: labels of the maskless test images (Sec. IV-A)

The 3,235 defective test images without a mask are counted as normal in the paper (as in Dinomaly2).
Counting them as anomalous or excluding them changes the three-run I-AUROC by at most 0.68 points
and does not change the ranking of the models. Three-run I-AUROC (normal / anomalous / excluded):
uniform 448 85.85 / 85.93 / 86.48, LBR 82.69 / 82.87 / 83.37. Pixel metrics are unaffected (empty masks).
File: [`results/analysis/variety_label_modes.csv`](results/analysis/variety_label_modes.csv).

#### Real-IAD: small defects with thresholds calibrated on held-out normals (Sec. IV-B)

Thresholds are calibrated on half of the normal objects of each category; false-positive rates are measured on the
other half (run 1 of each model). Realized image-level false-positive rates: 1.00-1.04% (nominal 1%) and
4.99-5.14% (nominal 5%). Defects of at most one 448-grid token (13,756 images; images whose cropped mask is empty
are counted as localization failures):

| Nominal FPR | Detection: uniform 448 / uniform 896 / LBR | Localization: uniform 448 / uniform 896 / LBR |
|:---:|:---:|:---:|
| 1% | 17.1 / 11.8 / 13.2 | 27.6 / 29.2 / 28.8 |
| 5% | 39.6 / 31.2 / 34.5 | 44.6 / 47.7 / 48.0 |

Files: [`results/analysis/small_defect_thresholds/`](results/analysis/small_defect_thresholds/).

#### Frozen-feature probe on a common grid (Sec. IV-C1)

<img src="docs/figures/probe_pooled_layers.png" alt="Per-layer pixel AP of the frozen DINOv3 probe" width="420">

Real-IAD frozen DINOv3 probe on a common 28 x 28 grid. Even after pooling 896 features to match the 448 grid, the
earliest two layers lose pixel AP. Pooling controls the number of positions but also changes the descriptors.

#### Training-free probe with capped reference tokens (Sec. IV-C1)

At 896 the normal reference tokens are capped to the count used at 448. Every layer drops further
(layer 2: 72.74 / 22.48 I-AUROC / P-AP, versus 75.85 / 27.49 uncapped and 79.89 / 34.82 at 448), so the
early-layer loss is not caused by the larger reference set; layers 7-9 still reach 54.42-58.13 P-AP versus
48.85-52.72 at 448. File: [`results/analysis/probe_capped_reference/`](results/analysis/probe_capped_reference/).

#### Training-free assignment search with DINOv3 (Sec. IV-C2)

The layer maps of the training-free probe are resized to a common 128 x 128 grid and averaged for each assignment of
448, 672 or 896 to layers 2-9; the image score is the mean of the top 1% of pixels. P-AP equals that of the per-layer
probe; I-AUROC differs from the per-layer table of the paper because the image score differs. The search uses test
images and serves as an analysis, not for model selection.

| Assignment | I-AUROC | P-AP |
|:---:|:---:|:---:|
| All layers at 448 | 89.51 | 55.97 |
| All layers at 672 | 89.60 | 60.76 |
| All layers at 896 | 89.12 | 61.37 |
| Layers 2-5 at 448, 6-9 at 896 (4:4) | 89.32 | 62.61 |
| Best resolution of each layer | 89.35 | 63.05 |
| Best of all 6,561 assignments (three tie) | 89.45-89.49 | 63.48 |

Over all 6,561 assignments, I-AUROC ranges from 89.12 to 89.80. File (including the 15 best assignments and all
depth-ordered two-resolution splits):
[`results/analysis/probe_dinov3/assignment_search.txt`](results/analysis/probe_dinov3/assignment_search.txt).

#### Training-free probe with DINOv2 (Sec. IV-C2)

Per-layer, per-resolution test without training on Real-IAD with a frozen DINOv2 ViT-B/14 with four register tokens
(%, same images, reference sets and scoring as the DINOv3 probe in the paper). Bold: best resolution of each layer.

| Layer | I-AUROC 224 | 336 | 448 | 672 | 896 | P-AP 224 | 336 | 448 | 672 | 896 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 2 | 77.35 | **78.94** | 78.80 | 77.38 | 74.07 | 26.19 | 32.96 | **34.84** | 30.76 | 26.63 |
| 3 | 82.35 | **84.40** | 84.35 | 83.31 | 80.95 | 32.36 | 41.41 | **44.50** | 41.34 | 37.74 |
| 4 | 85.83 | 87.71 | **87.91** | 87.30 | 85.53 | 37.31 | 46.26 | **50.02** | 48.53 | 46.09 |
| 5 | 86.68 | 88.27 | **88.48** | 88.28 | 88.05 | 36.70 | 46.21 | 50.52 | 52.44 | **53.19** |
| 6 | 85.94 | 87.65 | 87.83 | 87.92 | **88.11** | 35.12 | 44.40 | 48.69 | 51.47 | **54.13** |
| 7 | 87.26 | 88.57 | **89.18** | 88.90 | 88.62 | 36.09 | 45.48 | 50.65 | 55.25 | **57.35** |
| 8 | 87.23 | 88.26 | 88.80 | **88.84** | 88.35 | 34.46 | 43.66 | 49.39 | 54.65 | **57.26** |
| 9 | 87.60 | 88.81 | 89.33 | **89.48** | 89.22 | 35.09 | 43.33 | 48.41 | 53.63 | **56.21** |

File: [`results/analysis/probe_dinov2/layers.txt`](results/analysis/probe_dinov2/layers.txt). The DINOv3 values of the
paper are in [`results/analysis/probe_dinov3/`](results/analysis/probe_dinov3/).

The combinations and the assignment search use the fused scoring above (so I-AUROC differs from the per-layer table):

| Assignment | I-AUROC | P-AP |
|:---:|:---:|:---:|
| All layers at 448 | 90.45 | 57.91 |
| All layers at 896 | 89.85 | 62.61 |
| Layers 2-5 at 448, 6-9 at 896 (4:4) | 90.27 | 62.63 |
| Layers 2-5 at 896, 6-9 at 448 (reversed) | 90.21 | 62.06 |

The best of the 6,561 assignments reaches 63.92 P-AP. Marginal P-AP gain of reading each layer at 896 instead of 448
(averaged over all assignments of the other layers) and share of the 100 best assignments that read the layer at 448:

| Layer | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Gain at 896 (points) | +0.44 | +0.50 | +0.29 | +0.34 | +0.31 | +0.43 | +0.62 | +0.72 |
| Top 100 at 448 (%) | 3 | 2 | 59 | 33 | 56 | 20 | 1 | 0 |

File: [`results/analysis/probe_dinov2/fused_and_search.txt`](results/analysis/probe_dinov2/fused_and_search.txt).

#### Small-defect loss and rescue from 448 to 896 (Sec. IV-C3)

<img src="docs/figures/small_defect_loss_rescue.png" alt="Loss and rescue of small defects by layer" width="420">

Changing from 448 to 896 on 1,837 small Real-IAD defects (at most four 448 tokens) in the training-free probe.
Loss is the fraction of cases separated at 448 that fail at 896. Rescue is the fraction missed at 448 that pass at 896.
Because the denominators differ, subtracting these rates does not yield a net recovery rate. Shallow layers lose
48.8%-57.5% of the defects separated at 448 while rescuing at most 7.2% of the missed ones; at layer 8, loss and
rescue are 15.2% and 20.8%.

Source: [`results/analysis/small_defect_layer_rescue/summary.txt`](results/analysis/small_defect_layer_rescue/summary.txt). Separation of a defect = maximum score inside its mask
divided by the category's 95th percentile of normal per-image maxima; separated means separation > 1.
n = number of defects missed at 448 (the denominator of rescue).

| Layer | Loss (%) | Rescue (%) | n missed at 448 | Median separation 448 -> 896 |
|:---:|:---:|:---:|:---:|:---:|
| 2 | 52.7 | 3.9 | 1,213 | 0.855 -> 0.748 |
| 3 | 57.5 | 5.2 | 1,014 | 0.963 -> 0.828 |
| 4 | 56.5 | 5.6 | 966 | 0.981 -> 0.863 |
| 5 | 48.8 | 7.2 | 1,005 | 0.974 -> 0.884 |
| 6 | 39.5 | 11.2 | 941 | 0.995 -> 0.936 |
| 7 | 21.0 | 16.0 | 805 | 1.057 -> 1.009 |
| 8 | 15.2 | 20.8 | 750 | 1.088 -> 1.063 |
| 9 | 19.8 | 14.4 | 829 | 1.063 -> 1.002 |

#### Decoder controls (Sec. IV-E4)

Linear attention versus DLA, each trained with one view or with DSR, for uniform 448 and LBR (Real-IAD, one run each,
all trained on one RTX 5090). The full results are
in the [decoder controls table](#decoder-controls-on-real-iad-one-run); the attention-mechanism controls are
in the [attention-mechanism controls table](#attention-mechanism-controls-for-lbr-on-real-iad-mean-over-three-runs-unless-noted).
Files: [`results/realiad/decoder/`](results/realiad/decoder/), [`results/realiad/mechanism/`](results/realiad/mechanism/).

#### Real-IAD controls, two or three runs each (Sec. IV-C4 and IV-E5; I-AUROC / P-AP)

| Model | Run 1 | Run 2 | Run 3 |
|:---:|:---:|:---:|:---:|
| LBR (layers 2-6 at 448, 7-9 at 896) | 91.46 / 59.44 | 91.39 / 59.43 | 91.48 / 59.76 |
| Both views (mean) in every layer | 92.02 / 59.72 | 92.14 / 59.80 | 91.89 / 59.31 |
| Reversed (layers 2-6 at 896, 7-9 at 448) | 91.14 / 57.24 | 91.09 / 57.55 | - |
| 896 only in layers 2-4 | 91.10 / 55.29 | 90.92 / 55.48 | - |
| DLA self branch replaced by v_i | 91.44 / 59.72 | 91.51 / 59.60 | - |
| DLA without subtraction (fixed scale) | 91.25 / 59.45 | 91.05 / 58.75 | - |
| All layers at 448, taken from the 896 crop; decoder grid 28 x 28 | 91.37 / 48.07 | 91.37 / 48.33 | - |
| All layers at 448, taken from the 896 crop; decoder grid 56 x 56 | 91.31 / 53.36 | 91.19 / 52.95 | - |

Files: [`results/realiad/main/lbr_run{1,2,3}.csv`](results/realiad/main/), [`results/realiad/controls/`](results/realiad/controls/).

#### Information-presence test (Sec. IV-C5)

Real-IAD defects covering at most four tokens of the 448 grid (n = 1,882). Separation: maximum score inside the
defect divided by the 95th percentile of per-image maxima on normal test images. T: DINOv3 tokens (layers 2-9, CLC);
E: DINOv3 patch embedding (16 x 16 kernel) at stride 8; R: 8 x 8 RGB patches.

| | T | E | R |
|:---:|:---:|:---:|:---:|
| Separation > 1 | **60.3%** | 12.5% | 4.1% |
| Median separation | **1.084** | 0.555 | 0.342 |
| > 1 where T <= 1 | - | 1.6% | 0.4% |

File: [`results/analysis/information_presence/summary.txt`](results/analysis/information_presence/summary.txt)
(also by defect size).

#### Real-IAD: object-level paired intervals (Sec. IV-D)

Physical objects are resampled within categories with all their views (1,000 resamples, three runs per model,
unrounded scores). Paired differences of LBR (95% interval):

| Comparison | I-AUROC | I-AP |
|:---:|:---:|:---:|
| LBR - uniform 448 | +0.07 (-0.01, +0.15) | -0.18 (-0.28, -0.09) |
| LBR - uniform 896 | +0.94 (+0.89, +1.00) | +0.88 (+0.82, +0.95) |

Files: [`results/analysis/object_bootstrap/`](results/analysis/object_bootstrap/).

#### Further benchmark controls and nested ADNet subsets (Sec. IV-D; two runs unless noted)

- VisA, uniform 896: 98.68 / 61.61 and 98.60 / 61.86 (uniform 448: 98.80 / 55.20, LBR: 99.03 / 62.70, three runs).
- ADNet, uniform 896: 80.59 / 34.01 (uniform 448 and LBR over the same runs: 82.42 / 34.00 and 77.91 / 30.97).
  LBR P-AP ranges from 27.90 to 34.04 over three runs; uniform 448 from 33.78 to 34.60.
- Real-IAD Variety (runs 1-2): uniform 896 82.72 / 45.45, reversed (layers 2-6 at 896, 7-9 at 448) 67.50 / 36.11,
  both views in every layer 88.02 / 54.73 (uniform 448: 85.62 / 49.58, LBR: 82.57 / 48.33).
- Nested ADNet subsets (two chains, one run each, iterations scaled to keep updates per category fixed),
  P-AP of LBR minus uniform 448 on the 47 categories shared by all subsets:

| Training categories | 47 | 95 | 190 | 380 (three runs) |
|:---:|:---:|:---:|:---:|:---:|
| Chain 1 | +3.97 | +2.52 | +2.11 | -4.13 |
| Chain 2 | +4.07 | +4.05 | +3.38 | -1.67 |

  These subsets do not separate category count from total updates.
Files: [`results/benchmarks/visa/`](results/benchmarks/visa/), [`results/adnet/`](results/adnet/), [`results/variety/`](results/variety/).

#### Split sweep (Sec. IV-E2)

<img src="docs/figures/split_sweep.png" alt="Real-IAD split sweep" width="420">

Real-IAD split sweep (three-run means; numbers in the split-sweep table of [RESULTS.md](docs/RESULTS.md)). Each label
gives k, the number of layers read at 448. The upper right favors both measures. The full range includes uniform 448
(k = 8), which uses a smaller decoder grid. Among the displayed means, k = 5, 6, 7 are nondominated in these two metrics.

#### HomoAD reproduction (Sec. IV-E5; 448, common evaluator, two runs; I-AUROC / P-AP)

With synthesis: 91.36 / 45.84 and 91.35 / 45.60. Without synthesis: 91.26 / 47.68 and 90.99 / 48.10.
Each is below the corresponding published value; our uniform 448 model reaches 91.38 / 48.37 (three runs).
Files: [`results/realiad/homoad_reproduction/`](results/realiad/homoad_reproduction/).

#### Inference cost (Sec. IV-H)

Per preprocessed image on an RTX 5090 (FP32, batch one). Median latency over 200 trials after 30 warm-ups includes
both map and image scoring. Peak memory includes weights and is measured with one model loaded. Single models use
85.7M frozen and 63.8M trained parameters. The two-model system (448 image score + 896 map) shares the encoder and
runs sequentially or on two CUDA streams. Source: [`results/analysis/inference_cost/`](results/analysis/inference_cost/).

| Model | Encoder passes | Tokens | GMACs | Latency (ms) | Peak memory (MiB) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Uniform 448 | 1 (448) | 784 | 132.9 | 11.5 | 745 |
| Uniform 672 | 1 (672) | 1,764 | 330.4 | 19.2 | 888 |
| Uniform 896 | 1 (896) | 3,136 | 666.4 | 38.6 | 1,089 |
| LBR (layer-wise) | 2 (448 + 896) | 784 + 3,136 | 745.4 | 47.6 | 1,089 |
| Two models, sequential | 2 (448 + 896) | 784 + 3,136 | 799.3 | 50.3 | - |
| Two models, parallel | 2 (448 + 896) | 784 + 3,136 | 799.3 | 47.3 | - |

Early exit (encoder stopped after the last layer that is read; maps are identical to those of the full encoder):

| Model | GMACs | Latency (ms) |
|:---:|:---:|:---:|
| Uniform 448, to layer 9 | 119.9 | 10.5 |
| Uniform 672, to layer 9 | 295.8 | 17.6 |
| Uniform 896, to layer 9 | 591.6 | 34.9 |
| LBR, 448 view to layer 6 and 896 view to layer 9 | 637.9 | 41.0 |
| Two models, sequential | 711.5 | 45.2 |
| Two models, parallel | 711.5 | 42.5 |

Averaging both views at every layer versus LBR, measured in a separate run of
[`tools/cost_mix.py`](tools/cost_mix.py) under the same conditions (one model on the GPU at a time):

| Model | GMACs | Latency (ms) | GMACs, early exit | Latency, early exit (ms) | Peak memory (MiB) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Uniform 896 | 666.4 | 38.18 | 591.6 | 34.19 | 914 |
| LBR | 745.4 | 47.34 | 637.9 | 40.66 | 914 |
| Both views at every layer | 760.1 | 50.25 | 672.3 | 45.00 | 914 |

File: [`results/analysis/inference_cost/cost_mix_rtx5090.txt`](results/analysis/inference_cost/cost_mix_rtx5090.txt).
Peak memory in this run is measured after loading one model and differs from the separate measurement above.

#### Retrospective validation-based choice of the split (Sec. V-A)

The rule of Sec. V-A is applied to the 27 trained split-sweep models (k = 0..8, three runs each) with a fixed random
split of the 30 Real-IAD categories into 15 validation and 15 test categories (k: number of layers, starting from
layer 2, that read the 448 view). Q_k is the image-level recall of
defects covering at most one 448-grid token at a 1% false-positive rate (threshold on half of the normal objects,
rate measured on the other half), and δ is the largest allowed drop of Q_k below uniform 448 (points). The latency
budget B is 1.5 x the measured latency of uniform 896; the slowest mixed assignment takes
1.28 x as long, so no candidate is excluded.
- δ = infinity (no recall constraint): k = 5 in two runs, k = 3 in the third (test P-AP 58.51 versus 58.09 for k = 5);
  over 200 random category splits, k = 5 is chosen in 55.3% of cases, and the selected model's test P-AP is on average
  0.04 points below that of k = 5.
- δ <= 1: uniform 448 in every run (test P-AP 46.22 / 46.56 / 46.03), because every mixed candidate has lower
  small-defect recall than uniform 448 on the validation categories (test recall of uniform 448: 15.8 / 15.8 / 15.2;
  k = 5: 11.7 / 11.5 / 12.2).
- δ = 2 and 5: k = 8, 6, 6 and k = 7, 5, 5.

These models and their test images also informed the original split, so the check is retrospective.
Files: [`results/analysis/assignment_validation/`](results/analysis/assignment_validation/).

### More result tables

Expand a group to view its tables.

<details>
<summary><b>Real-IAD: resolution, split and image score</b></summary>

#### Resolution trade-off on Real-IAD (mean over three runs)

| Model | I-AUROC | P-AP |
|:---:|:---:|:---:|
| Uniform 448 | 91.38 | 48.37 |
| Uniform 896 | 90.50 | 58.78 |
| LBR | 91.44 | 59.54 |

#### Resolution study on Real-IAD (one run; shallow = layers 2-5, deep = layers 6-9)

| Model | I-AUROC | P-AP |
|:---:|:---:|:---:|
| Uniform 448 | 91.43 | 48.28 |
| Uniform 672 | 91.02 | 55.13 |
| Uniform 896 | 90.33 | 58.57 |
| Layers 2-5 at 448, 6-9 at 672 | 91.03 | 55.96 |
| Layers 2-5 at 448, 6-9 at 896 | 91.07 | 59.02 |
| Layers 2-5 at 896, 6-9 at 448 | 90.48 | 55.37 |

#### Split sweep on Real-IAD (mean over three runs)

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

#### Real-IAD with κ = 0.1% (mean over the listed runs; pixel metrics do not depend on κ)

| Model | Runs | I-AUROC | I-AP | I-F1 | I-AUROC range |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Uniform 448 | 3 | 92.03 | 90.47 | 83.32 | 91.91-92.23 |
| Uniform 896 | 3 | 92.09 | 90.46 | 83.52 | 91.96-92.17 |
| LBR | 3 | 92.82 | 91.22 | 84.43 | 92.80-92.85 |

#### Split chosen on 15 validation categories, reported on the 15 test categories (latency budget 1.5 x uniform 896)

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

#### Split chosen by P-AP on one half of the categories (1,000 random halvings; k = layers at 448)

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| chosen (%) | 0.9 | 0.5 | 0.2 | 8.8 | 0.0 | 89.6 | 0.0 | 0.0 | 0.0 |

</details>

<details>
<summary><b>Real-IAD: ablations, decoder and attention controls</b></summary>

#### Ablations on Real-IAD (mean over three runs)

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

#### Exploratory controls on Real-IAD (one run)

| Setting | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|
| Default (run 1) | 91.43 | 48.28 | 91.46 | 59.44 |
| Learned λ gate | 91.28 | 48.15 | 91.60 | 59.07 |
| CLC: average before LayerNorm | 91.17 | 48.62 | 91.18 | 58.70 |
| CLC: no LayerNorm | 90.54 | 48.29 | 73.34 | 39.34 |
| Targets: layers 2-6 / 7-9 | -- | -- | 90.77 | 59.26 |
| Layers 2-3 at 448, 4-5 at 672, 6-9 at 896 | -- | -- | 90.68 | 59.23 |
| Layers 2-5 at 448, 6-9 at 896 | -- | -- | 91.07 | 59.02 |

#### Decoder controls on Real-IAD (one run)

DLA: differential linear attention. DSR: dual-view stochastic reconstruction (two dropout masks per image). All four models of each column were trained on one RTX 5090.

| Attention / training | Uniform 448 I-AUROC | Uniform 448 P-AP | Uniform 448 AUPRO | LBR I-AUROC | LBR P-AP | LBR AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Linear attention, 1 view | 90.76 | 47.63 | 95.96 | 90.53 | 57.56 | 96.95 |
| Linear attention, DSR | 91.26 | 47.68 | 96.27 | 91.17 | 57.67 | 97.12 |
| DLA, 1 view | 91.46 | 48.70 | 96.27 | 91.49 | 59.62 | 97.38 |
| DLA, DSR | 91.62 | 48.31 | 96.55 | 91.34 | 58.92 | 97.37 |

#### Attention-mechanism controls for LBR on Real-IAD (mean over three runs unless noted)

| Setting | I-AUROC | P-AP |
|:---:|:---:|:---:|
| DLA (LBR) | 91.44 | 59.54 |
| Context includes the token itself | 91.46 | 59.53 |
| All query/key channels for context | 91.50 | 59.14 |
| No per-head RMSNorm | 91.45 | 58.75 |
| Linear attention + per-head RMSNorm | 91.46 | 59.36 |
| Self branch replaced by v_i (two runs) | 91.47 | 59.66 |
| No self subtraction (two runs) | 91.15 | 59.10 |

</details>

<details>
<summary><b>Other datasets and methods: Real-IAD Variety, HiAD, ADNet subsets</b></summary>

#### Real-IAD Variety (mean over runs 1-2)

| Model | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Both views in every layer | 88.02 | 97.75 | 94.73 | 92.36 | 54.73 | 54.73 | 81.06 |
| Uniform 448 | 85.62 | 97.28 | 94.41 | 91.84 | 49.58 | 51.00 | 78.79 |
| Uniform 896 | 82.72 | 96.61 | 94.08 | 90.46 | 45.45 | 47.47 | 78.20 |
| LBR | 82.57 | 96.59 | 94.09 | 91.16 | 48.33 | 49.55 | 78.53 |
| Reversed (layers 2-6 at 896, 7-9 at 448) | 67.50 | 91.97 | 93.50 | 89.56 | 36.11 | 40.07 | 73.63 |

#### Comparison with HiAD

| Method | MVTec AD I-AUROC | MVTec AD P-AP | VisA I-AUROC | VisA P-AP | MPDD I-AUROC | MPDD P-AP | BTAD I-AUROC | BTAD P-AP |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| HiAD + Dinomaly | 99.02 | 71.84 | 97.95 | 53.63 | 91.67 | 50.49 | 96.45 | 70.50 |
| HiAD + INP-Former | 94.70 | 62.38 | 89.81 | 43.27 | 86.52 | 39.74 | 95.55 | 70.58 |
| Ours, uniform 448 | 99.73 | 71.60 | 98.80 | 55.20 | 97.80 | 63.51 | 96.74 | 73.07 |
| Ours, LBR | 99.69 | 77.12 | 99.03 | 62.70 | 97.99 | 68.00 | 97.13 | 73.82 |

#### Comparison with HiAD on Real-IAD (HiAD + INP-Former not run)

| Method | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| HiAD + Dinomaly (one run) | 81.34 | 77.27 | 73.25 | 97.98 | 35.24 | 40.56 | 91.00 |
| Ours, LBR | 91.44 | 89.42 | 82.39 | 99.07 | 59.54 | 59.80 | 97.32 |

#### ADNet nested subsets, all categories of each subset (one run)

| Chain | Categories | Uniform 448 I-AUROC | Uniform 448 P-AP | LBR I-AUROC | LBR P-AP |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 47 | 91.57 | 46.00 | 91.62 | 49.97 |
| 1 | 95 | 87.43 | 43.85 | 87.34 | 46.26 |
| 1 | 190 | 86.13 | 40.76 | 84.90 | 43.10 |
| 2 | 47 | 87.98 | 44.06 | 88.00 | 48.13 |
| 2 | 95 | 88.20 | 45.40 | 88.69 | 49.00 |
| 2 | 190 | 84.91 | 37.06 | 84.58 | 40.02 |

#### ADNet nested subsets: mean over the 47 core categories of each chain (subset models: one run; 380 categories: mean over three runs)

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

</details>
<!-- END GENERATED RESULTS -->

## Limitations

* **Not every dataset benefits.** LBR is below uniform 448 on Real-IAD Variety (I-AUROC / P-AP 82.69 / 48.19 versus 85.85 / 49.76), ADNet (77.67 / 30.77 versus 82.66 / 34.20) and MANTA-Tiny (90.40 / 43.97 versus 90.87 / 44.54), three runs each. On nested ADNet subsets, the P-AP gain on 47 shared categories decreases as the number of training categories grows and becomes negative with all 380 ([details](#further-benchmark-controls-and-nested-adnet-subsets-sec-iv-d-two-runs-unless-noted)).
* **A simple alternative is stronger on two datasets.** Averaging both views in every layer outperforms the fixed LBR assignment on Real-IAD (two runs: 92.02 / 59.72 and 92.14 / 59.80, versus 91.46 / 59.44 and 91.39 / 59.43 for LBR) and on Real-IAD Variety (88.02 / 54.73 versus 82.57 / 48.33, runs 1-2). It has not been evaluated on the other datasets.
* **The assignment was chosen on Real-IAD test results.** Applied retrospectively with a category-level validation split, a validation rule recovers the LBR split in two of three runs, but selects uniform 448 when no loss in small-defect recall is allowed ([details](#retrospective-validation-based-choice-of-the-split-sec-v-a)).
* **Smallest defects.** For defects covering at most one 448-grid token, LBR detects fewer images than uniform 448 although it localizes them better: 35.5% versus 39.0% detected and 49.5% versus 44.5% localized with the thresholds of Table II of the paper (normal 95th percentile, three runs), and 13.2% versus 17.1% detected and 28.8% versus 27.6% localized with thresholds calibrated on held-out normal objects (1% false-positive rate, run 1).
* **Cost.** LBR needs two encoder passes: 47.6 ms per image versus 38.6 ms for uniform 896 and 11.5 ms for uniform 448 (RTX 5090, FP32, batch one).

## Terms

| Term | Meaning |
|---|---|
| Layer | block of the frozen DINOv3 ViT-B/16 encoder, numbered from 0; the reconstruction uses layers 2-9 |
| R<sub>s</sub>, R<sub>d</sub> | the two resolutions in the paper: R<sub>s</sub> = 448 (moderate) and R<sub>d</sub> = 896 (high) |
| Uniform 448 / 672 / 896 | all layers 2-9 read at one input resolution; uniform 448 is the single-resolution baseline, written "Ours, R<sub>s</sub> (all layers)" in the paper (result files: `baseline448`, `uniform672`, `uniform896`) |
| LBR | layers 2-6 read the 448 view and layers 7-9 the 896 view (result files: `lbr`) |
| I-AUROC, I-AP, I-F1 | image-level AUROC, average precision and maximal F1 |
| P-AUROC, P-AP, P-F1, AUPRO | pixel-level AUROC, average precision and maximal F1; area under the per-region overlap curve. Result files store these as fractions in columns `I_AUROC`, ..., `AUPRO` |
| κ (kappa) | fraction of the highest anomaly-map values averaged into the image score (1% unless noted) |
| k | number of layers, starting from layer 2, that read the 448 view (k = 0: uniform 896, k = 5: LBR, k = 8: uniform 448) |
| Q, δ | Q: recall of defects covering at most one 448-grid token at a 1% false-positive rate; δ: largest allowed drop of Q below uniform 448 in the validation rule (points) |
| CLC | Context-aware Layer Calibration: class-token recentering, resampling to a common grid and a frozen per-layer LayerNorm |
| DLA, λ | differential linear attention; λ scales the subtracted self response (0.5) |
| DSR | Dual-view Stochastic Reconstruction: two dropout masks per image, each with its own hard-mined loss (training alternative, not the default) |
| Mining factor | fraction of the gradient kept for easy tokens in the hard-mined loss |
| Run | an independent training run with its own seed |

## Repository layout

| Path | Contents |
|---|---|
| [`lbr/`](lbr/) | library |
| &nbsp;&nbsp;&nbsp;&nbsp;[`model.py`](lbr/model.py) | LBR model, builder, checkpoint loading |
| &nbsp;&nbsp;&nbsp;&nbsp;[`attention.py`](lbr/attention.py) | differential linear attention (DLA) and the attention controls |
| &nbsp;&nbsp;&nbsp;&nbsp;[`blocks.py`](lbr/blocks.py) | transformer blocks of the reconstruction network |
| &nbsp;&nbsp;&nbsp;&nbsp;[`data.py`](lbr/data.py) | datasets (Real-IAD layout and folder layout) and preprocessing |
| &nbsp;&nbsp;&nbsp;&nbsp;[`evaluation.py`](lbr/evaluation.py) | anomaly maps, image scores, metrics (incl. AUPRO) |
| &nbsp;&nbsp;&nbsp;&nbsp;[`losses.py`](lbr/losses.py) | hard-mined cosine objective |
| &nbsp;&nbsp;&nbsp;&nbsp;[`schedule.py`](lbr/schedule.py), [`optim/`](lbr/optim/) | learning-rate schedule, StableAdamW |
| [`dinov3/`](dinov3/) | DINOv3 model code (see [NOTICE](NOTICE)) |
| [`tools/`](tools/) | training, evaluation and analysis scripts |
| &nbsp;&nbsp;&nbsp;&nbsp;[`train.py`](tools/train.py) | training (all datasets and ablations) |
| &nbsp;&nbsp;&nbsp;&nbsp;[`test.py`](tools/test.py) | evaluation under the common protocol |
| &nbsp;&nbsp;&nbsp;&nbsp;[`make_tables.py`](tools/make_tables.py) | recomputes the result tables from [`results/`](results/) |
| &nbsp;&nbsp;&nbsp;&nbsp;[`update_readme.py`](tools/update_readme.py) | copies the tables of [`docs/`](docs/) into this README |
| &nbsp;&nbsp;&nbsp;&nbsp;[`probe_layers.py`](tools/probe_layers.py) | training-free per-layer, per-resolution probe |
| &nbsp;&nbsp;&nbsp;&nbsp;[`probe_report.py`](tools/probe_report.py) | probe tables and assignment search |
| &nbsp;&nbsp;&nbsp;&nbsp;[`layer_rescue.py`](tools/layer_rescue.py) | per-layer loss / rescue of small defects at 896 |
| &nbsp;&nbsp;&nbsp;&nbsp;[`presence_test.py`](tools/presence_test.py) | information-presence test for small defects |
| &nbsp;&nbsp;&nbsp;&nbsp;[`analyze_per_image.py`](tools/analyze_per_image.py) | detection and localization by defect size; image-score statistics |
| &nbsp;&nbsp;&nbsp;&nbsp;[`assignment_validation.py`](tools/assignment_validation.py) | validation-based choice of the split |
| &nbsp;&nbsp;&nbsp;&nbsp;[`cost.py`](tools/cost.py) | latency, multiply-accumulates and memory |
| &nbsp;&nbsp;&nbsp;&nbsp;[`cost_mix.py`](tools/cost_mix.py) | cost of uniform 896, LBR and the averaging control, measured in one run |
| &nbsp;&nbsp;&nbsp;&nbsp;[`qualitative_figure.py`](tools/qualitative_figure.py) | qualitative comparison figure (Real-IAD) |
| &nbsp;&nbsp;&nbsp;&nbsp;[`paper_figures.py`](tools/paper_figures.py) | Fig. 1 and Fig. 3 of the paper, drawn from [`results/`](results/) |
| [`baselines/`](baselines/) | compared methods |
| &nbsp;&nbsp;&nbsp;&nbsp;[`dinomaly_dinov3/`](baselines/dinomaly_dinov3/) | Dinomaly with a DINOv3 encoder (Real-IAD reproduction) |
| &nbsp;&nbsp;&nbsp;&nbsp;[`hiad/`](baselines/hiad/) | HiAD: meta files, map export and scoring under the common protocol |
| [`scripts/`](scripts/) | training and evaluation commands of every reported run trained with this code (HiAD: [`baselines/hiad/`](baselines/hiad/); the HomoAD reproduction is not included) |
| [`configs/`](configs/) | category lists (ADNet, MANTA-Tiny, Real-IAD Variety, ADNet subsets) |
| [`results/`](results/) | per-category results of the reported runs (see [results/README.md](results/README.md)) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | all result tables, generated from [`results/`](results/) |
| [`docs/ADDITIONAL_RESULTS.md`](docs/ADDITIONAL_RESULTS.md) | additional results |

## Setup

```bash
pip install -r requirements.txt
```

The DINOv3 model code is included in [`dinov3/`](dinov3/), but the weights are not. Request access to the DINOv3 weights from the official repository, https://github.com/facebookresearch/dinov3 (access is granted by Meta under the DINOv3 License, https://ai.meta.com/resources/models-and-libraries/dinov3-license/), then place `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` in `weights/` (or pass `--encoder_weight`). The DINOv2 ViT-B/14 with registers (`dinov2_vitb14_reg4_pretrain.pth`, https://github.com/facebookresearch/dinov2) is needed only for the DINOv2 probe. Trained checkpoints are not distributed.

Datasets (official releases):

| Dataset | `--dataset` | `--data_root` contains |
|---|---|---|
| Real-IAD | `realiad` | `realiad_jsons/realiad_jsons/*.json`, `realiad_1024/` |
| Real-IAD Variety | `variety` | same layout as Real-IAD |
| MVTec AD | `mvtec` | one folder per category (`train/good`, `test/*`, `ground_truth/*`) |
| VisA | `visa` | the `1cls` split shipped with the dataset, same folder layout |
| MPDD | `mpdd` | same folder layout |
| BTAD | `btad` | `BTech_Dataset_transformed` |
| MVTec AD 2 | `mvtec2` | public test images with masks arranged as `test/{good,bad}`, `ground_truth/bad` |
| ADNet | `adnet` | `<domain>/<category>/...` in the folder layout; categories in [`configs/adnet_categories.txt`](configs/adnet_categories.txt) |
| MANTA-Tiny | `manta` | each of the five views of an object stored as a separate image, folder layout; categories in [`configs/manta_categories.txt`](configs/manta_categories.txt) |

For Real-IAD Variety, the defective test images without a defect mask ([`configs/variety_nomask_test.txt`](configs/variety_nomask_test.txt)) are evaluated as normal images.

## Training

```bash
# Real-IAD, LBR (layers 2-6 at 448, 7-9 at 896), 50,000 iterations, batch 8
python tools/train.py --dataset realiad --data_root data/Real-IAD \
    --layer_res 2:448,3:448,4:448,5:448,6:448,7:896,8:896,9:896 \
    --seed 1 --save_dir runs/realiad/lbr_run1

# Real-IAD, uniform 448 (single-resolution baseline)
python tools/train.py --dataset realiad --data_root data/Real-IAD \
    --layer_res 2:448,3:448,4:448,5:448,6:448,7:448,8:448,9:448 \
    --seed 1 --save_dir runs/realiad/baseline448_run1
```

The input crop is the highest resolution in `--layer_res` (resize to 8/7 of it, then center crop). Iterations: 50,000 for Real-IAD and Real-IAD Variety, 100,000 for ADNet and MANTA-Tiny, 20,000 for the other datasets. [`scripts/`](scripts/) lists the exact command of every reported run trained with this code, including all ablations and controls (`--lambda_mode`, `--objective/--views/--hm_factor`, `--attention`, `--clc`, `--groups`, `--dla_variant`, `--mix_views`, `--input_res/--grid_res`, ...). The HiAD runs are described in [`baselines/hiad/`](baselines/hiad/); the HomoAD reproduction was trained with a separate implementation that is not part of this repository.

## Evaluation

```bash
python tools/test.py --dataset realiad --data_root data/Real-IAD \
    --checkpoint runs/realiad/lbr_run1/checkpoint.pth --out results_new/realiad/lbr_run1
```

All models are scored against the same ground truth: masks resized to 512, center-cropped to 448 and resized to 256 x 256 with nearest-neighbor interpolation. The image score is the mean of the top 1% of the smoothed 256 x 256 map (`--kappa 0.001` for 0.1%). The output contains one row per category plus the mean over categories, and a per-image file. The scripts in [`scripts/`](scripts/) end with the evaluation commands of all their models.

## Baselines

* [`baselines/dinomaly_dinov3/train.py`](baselines/dinomaly_dinov3/train.py) trains and evaluates Dinomaly with the DINOv3 ViT-B/16 encoder on Real-IAD (448 input, batch 16, 50,000 iterations).
* [`baselines/hiad/`](baselines/hiad/) runs HiAD (Dinomaly and INP-Former detectors) from the official HiAD code and scores its maps with the same protocol as every other method; see [`baselines/hiad/README.md`](baselines/hiad/README.md).

## Reproducing the tables

[`results/`](results/) holds the per-category results of the reported runs. To recompute the tables in [`docs/RESULTS.md`](docs/RESULTS.md):

```bash
python tools/make_tables.py     # prints the tables of docs/RESULTS.md
python tools/update_readme.py   # copies docs/RESULTS.md and docs/ADDITIONAL_RESULTS.md into this README
```

Means over runs are taken over the per-run category means, each rounded to two decimals in percent.

## Reproducibility notes

* Training is deterministic for a given seed on a given machine (cuDNN deterministic mode). Retraining with the seeds in [`scripts/`](scripts/) reproduces the reported runs on the same software stack.
* `--recipe` (set automatically from `--dataset`) mirrors the two code paths that produced the reported models; the networks compute identical outputs and differ only in initialization bookkeeping, parameter count and compute. Real-IAD and Real-IAD Variety models (`realiad`) carry a frozen identity projection after each calibration LayerNorm and a λ gate whose output is not used; the other datasets (`folder`) do not. Checkpoints of either kind load with [`tools/test.py`](tools/test.py).
* Initialization of the folder-layout models uses `torch.nn.init.trunc_normal_`, whose sampling differs between PyTorch releases; bitwise reproduction of those runs therefore also requires the same PyTorch version. The Real-IAD recipe uses DINO's inverse-CDF sampling, implemented in [`lbr/model.py`](lbr/model.py). The Dinomaly baseline keeps Dinomaly's `torch.nn.init.trunc_normal_` and cuDNN benchmark mode, so it is not bitwise reproducible across machines.

## License

Code: MIT ([`LICENSE`](LICENSE)). Result files in [`results/`](results/): CC BY 4.0 ([`results/LICENSE`](results/LICENSE)). The DINOv3 code in [`dinov3/`](dinov3/) and the DINOv3 weights remain under the DINOv3 License; see [`NOTICE`](NOTICE).
