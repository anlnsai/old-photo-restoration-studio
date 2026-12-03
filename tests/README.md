# tests

Run with `python -m pytest tests -q` from the repository root. These tests need no GPU and no model weights.

| File | Covers |
|---|---|
| `test_stage1_data.py` | Stage 1 dataset classes (`DamageDataset`, `SyntheticTripletDataset`, `FaceRestorationDataset`, `ColorizationDataset`), `collect_damage_pairs`, and `src.dataloader` re-exports |
| `test_stage2_damage_detection.py` | Stage 2 `DamageDetectionUNet` shapes, `predict_damage_mask_tiled` Hann blending and blob filtering, `DamageDetector`, `OpenCVDamageDetector`, `reference_mask` / `mask_scores`, and `MaskCrops` |
| `test_colorization.py` | Gray / sepia / color classification (including an orange-toned color photo that must not be called sepia); every photo is colorized by default, color photos included; the older skip rule (`colorize_all=False`) returns a color photo unchanged; colorization can be switched off |
| `test_enhancement_helpers.py` | 4096 px output cap; minimum face size filter |
| `test_metrics.py` | PSNR, IoU / F1, colorfulness; SSIM and Delta E when scikit-image is installed |
| `test_pipeline.py` | Stage order and switches, skipped stages are logged, face weight is forwarded, alpha flattened to RGB, that Stage 3's output is the input of colorize and enhance, and that the repair options (fix fading, repair large damage) are forwarded and the shown mask is the one the repair used |
| `test_stage3_color_preserving.py` | The default repair: a color photo is unchanged outside the damage mask (bit for bit), gray and sepia photos get tone correction, unfaded gray photos do not, `fix_fading` corrects a color photo and keeps its color, large regions are skipped unless `repair_large_damage` is set, and the mask guard |
| `test_stage3_chroma.py` | The older opt-in `ChromaKeepingRepair` |

Checks that need the real models (a photo without faces skips GFPGAN, large image on a T4, deterministic output, tiny faces skipped) run as labelled cells in notebooks 04 (colorization) and 05 (enhancement).
