# Additional results

This page provides additional results, ordered by the section of the paper they relate to. Every table comes from a file in
[`results/`](../results/) (listed after each item). Values are in percent with two decimals unless noted; "runs" are
independent training runs. Model names and abbreviations are defined in the [README](../README.md#terms): uniform 448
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

## DLA self weight (Sec. III-F)

On 600 Real-IAD test images (20 per category) of three trained LBR models, the self weight w_i is at least 18.2
in every head of all eight DLA blocks (head medians 27.4-35.1), so the relative deviation eps/(w_i+eps) stays below
6e-8. Files: [`results/analysis/dla_self_weight/`](../results/analysis/dla_self_weight/).

## Real-IAD Variety: labels of the maskless test images (Sec. IV-A)

The 3,235 defective test images without a mask are counted as normal in the paper (as in Dinomaly2).
Counting them as anomalous or excluding them changes the three-run I-AUROC by at most 0.68 points
and does not change the ranking of the models. Three-run I-AUROC (normal / anomalous / excluded):
uniform 448 85.85 / 85.93 / 86.48, LBR 82.69 / 82.87 / 83.37. Pixel metrics are unaffected (empty masks).
File: [`results/analysis/variety_label_modes.csv`](../results/analysis/variety_label_modes.csv).

## Real-IAD: small defects with thresholds calibrated on held-out normals (Sec. IV-B)

Thresholds are calibrated on half of the normal objects of each category; false-positive rates are measured on the
other half (run 1 of each model). Realized image-level false-positive rates: 1.00-1.04% (nominal 1%) and
4.99-5.14% (nominal 5%). Defects of at most one 448-grid token (13,756 images; images whose cropped mask is empty
are counted as localization failures):

| Nominal FPR | Detection: uniform 448 / uniform 896 / LBR | Localization: uniform 448 / uniform 896 / LBR |
|:---:|:---:|:---:|
| 1% | 17.1 / 11.8 / 13.2 | 27.6 / 29.2 / 28.8 |
| 5% | 39.6 / 31.2 / 34.5 | 44.6 / 47.7 / 48.0 |

Files: [`results/analysis/small_defect_thresholds/`](../results/analysis/small_defect_thresholds/).

## Frozen-feature probe on a common grid (Sec. IV-C1)

<img src="figures/probe_pooled_layers.png" alt="Per-layer pixel AP of the frozen DINOv3 probe" width="420">

Real-IAD frozen DINOv3 probe on a common 28 x 28 grid. Even after pooling 896 features to match the 448 grid, the
earliest two layers lose pixel AP. Pooling controls the number of positions but also changes the descriptors.

## Training-free probe with capped reference tokens (Sec. IV-C1)

At 896 the normal reference tokens are capped to the count used at 448. Every layer drops further
(layer 2: 72.74 / 22.48 I-AUROC / P-AP, versus 75.85 / 27.49 uncapped and 79.89 / 34.82 at 448), so the
early-layer loss is not caused by the larger reference set; layers 7-9 still reach 54.42-58.13 P-AP versus
48.85-52.72 at 448. File: [`results/analysis/probe_capped_reference/`](../results/analysis/probe_capped_reference/).

## Training-free assignment search with DINOv3 (Sec. IV-C2)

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
[`results/analysis/probe_dinov3/assignment_search.txt`](../results/analysis/probe_dinov3/assignment_search.txt).

## Training-free probe with DINOv2 (Sec. IV-C2)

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

File: [`results/analysis/probe_dinov2/layers.txt`](../results/analysis/probe_dinov2/layers.txt). The DINOv3 values of the
paper are in [`results/analysis/probe_dinov3/`](../results/analysis/probe_dinov3/).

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

File: [`results/analysis/probe_dinov2/fused_and_search.txt`](../results/analysis/probe_dinov2/fused_and_search.txt).

## Small-defect loss and rescue from 448 to 896 (Sec. IV-C3)

<img src="figures/small_defect_loss_rescue.png" alt="Loss and rescue of small defects by layer" width="420">

Changing from 448 to 896 on 1,837 small Real-IAD defects (at most four 448 tokens) in the training-free probe.
Loss is the fraction of cases separated at 448 that fail at 896. Rescue is the fraction missed at 448 that pass at 896.
Because the denominators differ, subtracting these rates does not yield a net recovery rate. Shallow layers lose
48.8%-57.5% of the defects separated at 448 while rescuing at most 7.2% of the missed ones; at layer 8, loss and
rescue are 15.2% and 20.8%.

Source: [`results/analysis/small_defect_layer_rescue/summary.txt`](../results/analysis/small_defect_layer_rescue/summary.txt). Separation of a defect = maximum score inside its mask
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

## Decoder controls (Sec. IV-E4)

Linear attention versus DLA, each trained with one view or with DSR, for uniform 448 and LBR (Real-IAD, one run each,
all trained on one RTX 5090). The full results are
in the [decoder controls table](RESULTS.md#decoder-controls-on-real-iad-one-run); the attention-mechanism controls are
in the [attention-mechanism controls table](RESULTS.md#attention-mechanism-controls-for-lbr-on-real-iad-mean-over-three-runs-unless-noted).
Files: [`results/realiad/decoder/`](../results/realiad/decoder/), [`results/realiad/mechanism/`](../results/realiad/mechanism/).

## Real-IAD controls, two or three runs each (Sec. IV-C4 and IV-E5; I-AUROC / P-AP)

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

Files: [`results/realiad/main/lbr_run{1,2,3}.csv`](../results/realiad/main/), [`results/realiad/controls/`](../results/realiad/controls/).

## Information-presence test (Sec. IV-C5)

Real-IAD defects covering at most four tokens of the 448 grid (n = 1,882). Separation: maximum score inside the
defect divided by the 95th percentile of per-image maxima on normal test images. T: DINOv3 tokens (layers 2-9, CLC);
E: DINOv3 patch embedding (16 x 16 kernel) at stride 8; R: 8 x 8 RGB patches.

| | T | E | R |
|:---:|:---:|:---:|:---:|
| Separation > 1 | **60.3%** | 12.5% | 4.1% |
| Median separation | **1.084** | 0.555 | 0.342 |
| > 1 where T <= 1 | - | 1.6% | 0.4% |

File: [`results/analysis/information_presence/summary.txt`](../results/analysis/information_presence/summary.txt)
(also by defect size).

## Real-IAD: object-level paired intervals (Sec. IV-D)

Physical objects are resampled within categories with all their views (1,000 resamples, three runs per model,
unrounded scores). Paired differences of LBR (95% interval):

| Comparison | I-AUROC | I-AP |
|:---:|:---:|:---:|
| LBR - uniform 448 | +0.07 (-0.01, +0.15) | -0.18 (-0.28, -0.09) |
| LBR - uniform 896 | +0.94 (+0.89, +1.00) | +0.88 (+0.82, +0.95) |

Files: [`results/analysis/object_bootstrap/`](../results/analysis/object_bootstrap/).

## Further benchmark controls and nested ADNet subsets (Sec. IV-D; two runs unless noted)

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
Files: [`results/benchmarks/visa/`](../results/benchmarks/visa/), [`results/adnet/`](../results/adnet/), [`results/variety/`](../results/variety/).

## Split sweep (Sec. IV-E2)

<img src="figures/split_sweep.png" alt="Real-IAD split sweep" width="420">

Real-IAD split sweep (three-run means; numbers in the split-sweep table of [RESULTS.md](RESULTS.md)). Each label
gives k, the number of layers read at 448. The upper right favors both measures. The full range includes uniform 448
(k = 8), which uses a smaller decoder grid. Among the displayed means, k = 5, 6, 7 are nondominated in these two metrics.

## HomoAD reproduction (Sec. IV-E5; 448, common evaluator, two runs; I-AUROC / P-AP)

With synthesis: 91.36 / 45.84 and 91.35 / 45.60. Without synthesis: 91.26 / 47.68 and 90.99 / 48.10.
Each is below the corresponding published value; our uniform 448 model reaches 91.38 / 48.37 (three runs).
Files: [`results/realiad/homoad_reproduction/`](../results/realiad/homoad_reproduction/).

## Inference cost (Sec. IV-H)

Per preprocessed image on an RTX 5090 (FP32, batch one). Median latency over 200 trials after 30 warm-ups includes
both map and image scoring. Peak memory includes weights and is measured with one model loaded. Single models use
85.7M frozen and 63.8M trained parameters. The two-model system (448 image score + 896 map) shares the encoder and
runs sequentially or on two CUDA streams. Source: [`results/analysis/inference_cost/`](../results/analysis/inference_cost/).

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
[`tools/cost_mix.py`](../tools/cost_mix.py) under the same conditions (one model on the GPU at a time):

| Model | GMACs | Latency (ms) | GMACs, early exit | Latency, early exit (ms) | Peak memory (MiB) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Uniform 896 | 666.4 | 38.18 | 591.6 | 34.19 | 914 |
| LBR | 745.4 | 47.34 | 637.9 | 40.66 | 914 |
| Both views at every layer | 760.1 | 50.25 | 672.3 | 45.00 | 914 |

File: [`results/analysis/inference_cost/cost_mix_rtx5090.txt`](../results/analysis/inference_cost/cost_mix_rtx5090.txt).
Peak memory in this run is measured after loading one model and differs from the separate measurement above.

## Retrospective validation-based choice of the split (Sec. V-A)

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
Files: [`results/analysis/assignment_validation/`](../results/analysis/assignment_validation/).
