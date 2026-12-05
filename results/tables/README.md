# Tables

Result tables written by the notebooks and cited in the README and the report.

| File | Notebook | Contents |
|---|---|---|
| `repair_test_results.csv` | 03 | Repair methods on 497 OpenPhoto test photos |
| `repair_test_by_color_class.csv` | 03 | Repair results by color class (gray, sepia, color) |
| `repair_detector_real_damage.csv` | 03 | Damage detectors on held-out real damage (ARTeFACT) |
| `colorization/selected_colorizer.json` | 04 | Selected colorizer and settings |
| `enhancement/selected_enhancer.json` | 05 | Selected enhancement models and settings |
| `s6_pipeline_ablation.csv` | 06 | Pipeline ablation on 40 test photos |
| `s6_pipeline_per_image.csv`, `s6_pipeline_paired_vs_input.csv` | 06 | Per-photo scores and bootstrap gains against the input |
| `s6_pipeline_runtime.csv` | 06 | Runtime per stage |
| `s6_detection.csv` | 06 | Damage detection IoU and F1 |
| `s6_film_scans*.csv` | 06 | Results on the 44 real film scans |
| `s6_keepchroma_openphoto.csv` | 06 | Keep-chroma repair on OpenPhoto |
| `s2_*.csv`, `s7_*.csv` | 03 (earlier versions) | Earlier repair experiments |

Metrics: PSNR and SSIM (higher is better), LPIPS and Delta E (lower is better).
