# tables

Result tables written by the notebooks. Each notebook shows its tables in full; the files here are the ones the report and the README cite.

## Current notebooks

| File | Notebook | Contents |
|---|---|---|
| `repair_test_results.csv` | 03, Table 2 | Seven repair methods on the 497 OpenPhoto test photos: PSNR, SSIM, LPIPS (luminance), PSNR inside the reference damage mask, RGB PSNR, Delta E, runtime |
| `repair_test_by_color_class.csv` | 03, Table 3 | Our repair by color class of the damaged photo (gray, sepia, color) |
| `repair_detector_real_damage.csv` | 03, Table 5 | The three damage detectors on held-out real damage (ARTeFACT) and on OpenPhoto |
| `enhancement/selected_enhancer.json` | 05, section 6.4 | The enhancement models kept by the selection rule: Real-ESRGAN x4 (detail 0.5) and GFPGAN v1.4 on faces (weight 0.7) |
| `colorization/selected_colorizer.json` | 04, section 5 | The colorizer chosen by the selection rule: `ddcolor_artistic` at `chroma_scale` 0.5 (mean LPIPS 0.306 on 150 photos) |

The per-photo tables (repair, colorization, enhancement) and the other tables of notebooks 04 and 05 are written to `results/tables/` when a notebook runs; they are not committed, and their values are in the notebooks' tables.

## Earlier versions

The tables below come from earlier versions of notebooks 03 and 06 (before the detector trained on real damage, and before every photo was colorized). They are kept because the report's earlier drafts cite them.

## `s2_repair_ablation.csv`

One row per method, in the order of the notebook's results table. Methods trained with three seeds (42, 123 and 999) show mean ± sample standard deviation.

* `Method`: unrepaired input, classical repair (inpaint + denoise + contrast), classical repair on masked pixels only, pretrained Wan et al. (2020), fine-tuned Wan et al., learned tone correction, the full pipeline (adapted detector + tone correction + LaMa), and three comparisons using the adapted detector's masks (classical masked-only, fine-tuned Wan et al., tone correction + classical inpainting).
* `PSNR_Y_dB`, `SSIM_Y`: whole-photo PSNR and SSIM.
* `LPIPS_Y`: LPIPS (AlexNet, `lpips` package); lower is better.
* `MaskedPSNR_Y_dB`: PSNR inside the reference damage mask (derived from each damaged/clean pair, `src/reference_masks.py`), so every method is scored on the same pixels whatever mask it was given.
* `PSNR_RGB_dB`: RGB PSNR against the colour original, for reference only (OpenPhoto damage removes colour, which is the colorization notebook's job).
* `Runtime_ms_median`: median time per photo (OpenCV on CPU, neural models on a Colab L4 GPU).

## `s2_repair_per_image.csv`

One row per test photo and method; seeded methods appear once per seed. Columns: `id`, `psnr_y`, `ssim_y`, `lpips_y`, `masked_psnr_y`, `psnr_rgb`, `runtime_ms`, `method`. `masked_psnr_y` is empty when the reference mask is empty.

## `s2_repair_paired_vs_input.csv`

Per-photo difference of each method against the unrepaired input, for each metric, over all photos and over the 443 photos whose reference mask is not empty. `mean_gain_vs_input` is positive when the method is better (for LPIPS the sign is flipped so higher is better). `ci95_low` and `ci95_high` are a 5,000-sample paired bootstrap over photos; `share_improved` is the fraction of photos that got better.

## `s2_repair_components.csv`

What each part of the pipeline contributes, and how far it is from an upper bound. Rows: unrepaired input; tone correction only; tone + classical inpainting (adapted masks); tone + LaMa (adapted masks, the full pipeline); tone + LaMa with reference masks; perfect hole filling (clean pixels pasted into the reference mask, tone untouched); perfect tone correction (best possible global tone curve, no inpainting). Reference masks and the two upper bounds use the clean original, so they are analysis only, not methods the application can run. Columns: PSNR, SSIM, LPIPS and PSNR inside the reference mask (100 dB is the cap for identical pixels).

## `s7_color_preserving_heldout.csv`, `s7_color_preserving_summary.csv` and `s7_color_preserving_summary_guard_color_only.csv`

The color-preserving repair (the default since notebook 03, section 16) on held-out photos: 497 OpenPhoto test photos and 22 held-out real film scans. The first file has one row per photo, method and stage; the summary gives the means for the run in section 16.7, where the mask guard was applied to every photo. The `guard_color_only` summary gives the scores of the current default, where the guard applies to color photos only (gray and sepia photos are repaired over the whole detected mask); it is derived from the per-photo file without re-running, because the repair is deterministic. Columns: `psnr`, `ssim`, `lpips`, `delta_e` (CIEDE2000, lower is better) and `better_than_input_pct`, the share of photos with higher PSNR than the damaged input.

## `s6_film_scans_color_preserving.csv` and `s6_film_scans_color_preserving_summary.csv`

The color-preserving repair and the full pipeline on all 44 real film scans (notebook 06). One row per scan: color class, whether tone correction ran, the share of pixels repaired, whether every pixel outside the mask is unchanged, runtimes, and PSNR, SSIM, LPIPS and Delta E for the damaged input, the repair and the full pipeline. The summary gives the means next to the earlier pipelines.
