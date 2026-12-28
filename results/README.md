# Results

One CSV per trained model (`<model>_run<k>.csv`): one row per category and a final `MEAN` row (mean over categories); metrics are fractions in [0, 1]. Unless noted, every file comes from [`tools/test.py`](../tools/test.py) (or the identical earlier evaluator) under the common protocol: masks resized to 512, center-cropped to 448 and compared at 256 x 256; image score = mean of the top 1% of the smoothed map. [`tools/make_tables.py`](../tools/make_tables.py) recomputes the tables in [`docs/RESULTS.md`](../docs/RESULTS.md) from these files. File names use short identifiers: `baseline448` = uniform 448 (all layers at 448), `uniform672`, `uniform896`, `lbr` = LBR (layers 2-6 at 448, 7-9 at 896); see the [terms](../README.md#terms).

Files marked *(training log)* were taken from the evaluation at the end of training, which uses the same protocol for 448-input models; their values have four decimals.

| Folder | Content |
|---|---|
| [`realiad/main/`](realiad/main/) | `baseline448`, `uniform896`, `lbr` (three runs each) |
| [`realiad/kappa0.001/`](realiad/kappa0.001/) | the `main/` models re-evaluated with the 0.1% image score (three runs each; computed with `--no_pro`, so AUPRO is empty; pixel metrics equal those in `main/`) |
| [`realiad/resolution/`](realiad/resolution/) | one-run resolution study: uniform 448 / 672 / 896; layers 2-5 at 448 with 6-9 at 672 or 896; layers 2-5 at 896 with 6-9 at 448 (`shallow896_deep448`) |
| [`realiad/split/`](realiad/split/) | split sweep `k1`..`k4`, `k6`, `k7`: layers 2..k+1 at 448, the rest at 896 (k = 0, 5, 8 are in `main/`) |
| [`realiad/ablation/`](realiad/ablation/) | `lbr_*` and `baseline448_*` *(training log)*: lambda = 0, views / mining factor, batch 16, Dinomaly recipe (three runs); learned lambda gate, CLC variants, reconstruction groups 2-6 / 7-9, layers 4-5 at 672 (one run) |
| [`realiad/decoder/`](realiad/decoder/) | linear attention vs DLA, single view vs DSR (one run each, all trained on one RTX 5090); `baseline448_*` *(training log)* |
| [`realiad/mechanism/`](realiad/mechanism/) | LBR attention-mechanism controls (three runs each): `include_self` (context includes the token itself), `full_qk` (all query/key channels for context), `no_head_norm` (no per-head RMSNorm), `linear_rmsnorm` (linear attention with per-head RMSNorm) |
| [`realiad/dinomaly_reproduction/`](realiad/dinomaly_reproduction/) | Dinomaly (official Real-IAD training script and recipe) with the encoder replaced by DINOv3 ViT-B/16 and the input resized to 512 and cropped to 448 *(training log)*; run 2 stopped with a NaN loss |
| [`benchmarks/<dataset>/`](benchmarks/) | MVTec AD, VisA, MPDD, BTAD, MVTec AD 2: `baseline448` *(training log)* and `lbr`, three runs |
| [`variety/`](variety/) | Real-IAD Variety: `baseline448`, `lbr` (three runs); `uniform896`, `reversed_split` (layers 2-6 at 896, 7-9 at 448), `mix` (both views averaged in every layer) (runs 1-2) |
| [`adnet/`](adnet/), [`manta/`](manta/) | ADNet and MANTA-Tiny: `baseline448`, `lbr` (three runs); ADNet `uniform896` (runs 1-2) |
| [`adnet/subsets/`](adnet/subsets/) | nested ADNet subsets of 47, 95 and 190 categories (two chains, one run); category lists in [`configs/adnet_subsets/`](../configs/adnet_subsets/) |
| [`hiad/`](hiad/) | HiAD with Dinomaly and INP-Former detectors (DINOv3 ViT-B/16, 896 input, 448 patches), maps scored by the common evaluator |
| [`analysis/assignment_validation/`](analysis/assignment_validation/) | validation-based choice of the split ([`tools/assignment_validation.py`](../tools/assignment_validation.py)): selections without (`nolatency_*`) and with (`withlatency_*`) the latency budget of 1.5 x uniform 896; `latency_k.json` holds the measured FP32 median latency (ms, batch 1) of k = 0..8 used for the budget |
| [`realiad/controls/`](realiad/controls/) | two runs each: `both_views_every_block` (mean of both calibrated views in every layer), `reversed_split` (layers 2-6 at 896, 7-9 at 448), `high_res_blocks2to4` (only layers 2-4 at 896), `dla_self_value` (self branch replaced by v_i), `dla_zero_subtraction`, `crop448_from896_grid28` / `crop448_from896_grid56` (all layers at 448, with the 448 view taken from the 896 crop; decoder grid 28 x 28 or 56 x 56) |
| [`realiad/homoad_reproduction/`](realiad/homoad_reproduction/) | HomoAD retrained at 448 under the common evaluator, with and without its synthesis (two runs each; trained with a separate implementation that is not part of this repository) |
| [`benchmarks/visa/uniform896_run*`](benchmarks/visa/) | VisA, all layers at 896 (two runs) |
| [`analysis/small_defect_thresholds/`](analysis/small_defect_thresholds/) | detection and localization by defect size with thresholds from all normal test images (`paper`) or calibrated on half of the normal objects (`heldout_1`, `heldout_5`); run 1 of each model |
| [`analysis/object_bootstrap/`](analysis/object_bootstrap/) | paired intervals from resampling physical objects (all views together), LBR versus 448 and versus uniform 896, three runs per model |
| [`analysis/variety_label_modes.csv`](analysis/variety_label_modes.csv) | Real-IAD Variety image metrics with the 3,235 maskless test images counted as normal (B), anomalous (A) or excluded |
| [`analysis/dla_self_weight/`](analysis/dla_self_weight/) | per-layer, per-head quantiles of the DLA self weight w_i and of eps/(w_i+eps) on 600 test images, three LBR models |
| [`analysis/probe_capped_reference/`](analysis/probe_capped_reference/) | training-free probe at 896 with the normal reference tokens capped to the count at 448 |
| [`analysis/qualitative/`](analysis/qualitative/) | scores, thresholds and selection of the qualitative figure |
| [`analysis/small_defect_layer_rescue/`](analysis/small_defect_layer_rescue/) | per-layer loss and rescue of 1,837 small Real-IAD defects from 448 to 896 in the training-free probe ([`tools/layer_rescue.py`](../tools/layer_rescue.py)) |
| [`analysis/inference_cost/`](analysis/inference_cost/) | latency, multiply-accumulates and peak memory on an RTX 5090, FP32, batch one ([`tools/cost.py`](../tools/cost.py); averaging control: [`tools/cost_mix.py`](../tools/cost_mix.py)) |
| [`analysis/probe_dinov3/`](analysis/probe_dinov3/) | training-free per-layer, per-resolution probe with frozen DINOv3 (inputs 224-896; the per-layer table of the paper) and the search over all 6,561 assignments (`assignment_search.txt`) |
| [`analysis/probe_dinov2/`](analysis/probe_dinov2/) | the same probe with frozen DINOv2 ViT-B/14 with four registers, with combinations and assignment search (`fused_and_search.txt`) |
| [`analysis/information_presence/`](analysis/information_presence/) | information-presence test: DINOv3 tokens versus stride-8 patch embeddings and raw 8 x 8 RGB patches on 1,882 small defects ([`tools/presence_test.py`](../tools/presence_test.py)) |
