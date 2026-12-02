# Old Photo Restoration Studio

Upload a scratched, dusty or faded photo. The pipeline finds the damage, repairs it, colorizes black-and-white and sepia photos, and sharpens the result, showing every step side by side.

**AAI-521 Applied Computer Vision for AI** · University of San Diego, MS Applied AI · final submission **Dec 7, 2026** · [Design document](https://docs.google.com/document/d/1BthOZSz6qmEfQ5B_y1QgVHVGNM1ZIqOb6d503z2xINA/edit?tab=t.0)

![Four photos before and after the full pipeline in the app: a gray photo with a crack and a damaged sepia print come out repaired and colorized; a color film scan and a color portrait print keep their colors](results/figures/app_full_pipeline_examples.png)
<sub>The Gradio app with all four stages on: a synthetic OpenPhoto test photo, a held-out real film scan and two real damaged prints from ARTeFACT. Gray and sepia photos are repaired and colorized (the colors are a plausible guess); color photos are changed only where damage was detected. More examples, including where the detector misses damage, are in notebook 03, sections 12 and 16.8.</sub>

## How it works

| # | Stage | Model | What it does |
|---|---|---|---|
| 1 | Detect damage | U-Net, fine-tuned on OpenPhoto and on real damage (ARTeFACT) | Finds scratches, dust, cracks and tears |
| 2 | Repair | Learned tone correction + LaMa inpainting | Fills the detected damage and anything painted over in the app; corrects fading on gray and sepia photos |
| 3 | Colorize | `ddcolor_artistic`, `chroma_scale` 0.5 (selected in notebook 04 from `ddcolor_artistic`, `ddcolor_modelscope` and `SIGGRAPH17`, a statistical tie) | Adds color to gray and sepia photos; skips photos already in color |
| 4 | Enhance | Real-ESRGAN + GFPGAN | 4× upscaling and face restoration, keeping the input's colors |

**A color photo keeps its colors from input to output.** The repair changes it only where it is damaged (every other pixel comes back exactly as it was, and a test checks this), the colorizer skips it, and the enhancement keeps the hue, saturation and tone it receives, adding only fine detail. Gray and sepia photos are repaired over everything the detector finds and keep their own tint (the repair never turns a photo gray); the colorization stage then adds color.

**Tears and large cracks: paint over them.** The input photo in the app has a brush; whatever you paint is always repaired, completely, on any photo. The detector finds most synthetic damage; trained on real damage too, it now finds 15% to 22% of the hand-marked tears and losses on held-out real photos (about 6% before), and on real color scans most of its large detections are edges and text, so large detected regions are skipped on color photos unless marked (notebook 03, section 16.11). Two more options: *fix fading* (also corrects fading on color photos) and *repair every detected region* on color photos.

## Results at a glance

PSNR in color against the clean original or an expert restoration, on held-out photos (higher is better).

| Repair | Synthetic damage (OpenPhoto, 497 photos) | Real film scans (22 photos) |
|---|---|---|
| Damaged input | 18.58 dB | **39.70 dB** |
| Repair that turns photos gray (earlier version) | **21.96 dB** | 21.35 dB |
| **Color-preserving repair (default)** | 20.84 dB | 37.08 dB |

- **On synthetic damage the learned repair works.** On luminance it improves the damaged photo by +7.1 dB (95% CI +6.4 to +7.7), while classical OpenCV repair makes photos worse. The default gives up some of that to leave color photos untouched; with *fix fading* on, faded color photos score 22.29 dB.
- **On real scans it is far better than before, but does not yet beat leaving the scan alone.** The damage detector is the main limit: even after training on real damage (ARTeFACT) it finds 15% to 22% of the hand-marked tears and losses on held-out real photos, and it also flags some clothing and texture. Damage marked with the brush is repaired completely. The scores in this table were measured with the earlier, OpenPhoto-only detector (notebook 03, section 16.12).
- **Colorization and enhancement improve how photos look to the metrics (LPIPS 0.259 after repair to 0.241), but not their color accuracy.** ΔE stays at about 11.4, because the colors are a plausible guess, and no user study was run.

<details>
<summary><b>Detailed results</b></summary>

**Repair on OpenPhoto** (497 test photos, luminance; `results/tables/s2_repair_ablation.csv`, notebook 03)

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Damaged input | 21.65 | 0.855 | 0.172 |
| Classical (OpenCV inpaint + denoise + contrast) | 20.12 | 0.825 | 0.225 |
| Wan et al. (2020), pretrained | 21.76 | 0.806 | 0.209 |
| Wan et al., fine-tuned (3 seeds) | 23.89 | 0.828 | 0.198 |
| Tone correction only (3 seeds) | 27.89 | 0.890 | 0.155 |
| **Adapted detector + tone correction + LaMa** | **28.73** | 0.886 | **0.133** |

**Color-preserving repair** (held out, color, repair only; `results/tables/s7_color_preserving_summary_guard_color_only.csv`, notebook 03 section 16.7)

| Repair | Film scans PSNR / ΔE | OpenPhoto PSNR / ΔE |
|---|---|---|
| Damaged input | 39.70 / 0.49 | 18.58 / 14.17 |
| Earlier repair (turned every photo gray) | 21.35 / 11.28 | 21.96 / 10.47 |
| **Color-preserving repair (default)** | **37.08 / 0.54** | 20.84 / 11.69 |

On OpenPhoto's faded color photos, the *fix fading* option scores 22.29 dB against 21.86 dB for the earlier repair, keeping the photo's own colors.

**Whole pipeline** (38 OpenPhoto test photos, color; `results/tables/s6_pipeline_ablation.csv`, notebook 06; the default repair, `ddcolor_artistic` at `chroma_scale` 0.5, Real-ESRGAN with `detail` 0.5)

| Run | PSNR (dB) ↑ | LPIPS ↓ | ΔE ↓ | Runtime (s) |
|---|---|---|---|---|
| Damaged input | 19.92 | 0.284 | 12.44 | 0 |
| Repair only | 21.31 | 0.259 | 11.38 | 1.07 |
| Repair + colorization | **21.58** | 0.248 | 11.41 | 1.44 |
| All stages | 21.55 | **0.241** | **11.37** | 3.42 |

The full pipeline improves on the damaged input with confidence on PSNR (+1.6 dB, 95% CI +0.4 to +3.1) and on LPIPS (+0.044, CI +0.023 to +0.068); colorization improves LPIPS and leaves ΔE where the repair put it, because the colorizer skips photos that kept their color and the colors it adds are a plausible guess. The repair alone gains +1.4 dB (CI +0.3 to +2.5), less than the earlier repair that corrected every photo's tone (+3.2 dB), because color photos now change only where they are damaged.

On all 44 real film scans the full pipeline with the default repair scores 35.9 dB (damaged scan 41.6 dB; it is better on 1 scan); the repair alone scores 38.1 dB, better on 4 scans (`results/tables/s6_film_scans_color_preserving_summary.csv`).

**Damage detection** (OpenPhoto): the adapted U-Net reaches IoU 0.38 and F1 0.51 and the detector trained on real damage (the default) 0.38 and 0.50, against 0.14 for the original U-Net and 0.09 for an OpenCV threshold.

**Colorization** (notebook 04; the 39 local test photos, repaired by the default repair, sorted into color 20, gray 10 and sepia 9; only gray and sepia photos are colorized, 19 photos, and they are not tone-corrected unless gray): three colorizers are compared. Against the repaired photo without colorization (ΔE 11.76, LPIPS 0.271), `SIGGRAPH17` scores ΔE 11.62 and LPIPS 0.256, `ddcolor_artistic` 12.83 and 0.261 and `ddcolor_modelscope` 12.95 and 0.267, so all three lower LPIPS and none lowers ΔE by much. They are statistically tied on LPIPS (paired bootstrap interval of the difference between `SIGGRAPH17` and `ddcolor_artistic`: -0.036 to +0.059). The selection rule (lower LPIPS than no colorization, then lowest LPIPS, then photos won on ties, then pinned weights) picks `ddcolor_artistic`, which wins the tie-break by one photo (6 against 5 for `SIGGRAPH17`; `ddcolor_modelscope` wins 8 of 19 photos). `SIGGRAPH17` has the lowest mean, mostly from the 9 sepia photos (ΔE 12.55 and LPIPS 0.253 against about 16.5 and 0.29 for DDColor; the reason was not investigated), but the later stages load DDColor checkpoints only. DDColor is best with muted color (LPIPS lowest at a strength of 0.25 and worse than no colorization from 0.75), and `chroma_scale = 0.5` was kept for all runs. The weights are pinned to Hugging Face revisions (`aa10f72f` for `ddcolor_artistic`, `060f6749` for `ddcolor_modelscope`).

**Enhancement** (notebook 05, section 7d): keeping the input's colors and tone (`preserve_color=True`, default) lowers the color change that Real-ESRGAN and GFPGAN add from ΔE 1.72 to 0.92 and raises PSNR against the clean photo from 28.54 to 28.93 dB on 80 color test photos (128 → 512 px), with the same LPIPS (0.234).

**Large cracks and tears** (notebook 03, section 16.11): on 205 color test photos, marking the damage raises PSNR inside it from 17.16 to 18.56 dB. No width, contrast or color test separated real cracks from false detections well enough to repair large regions on color photos automatically.

**Detector trained on real damage** (notebook 03, section 16.12; `models/damage_detection_unet_real.pt`, threshold 0.6, the default): on 42 held-out ARTeFACT items it finds 15.3% of the large damage (6.5% before) with precision 0.30 (0.17), and 21.5% (6.4%) on the 8 held-out photographs. On OpenPhoto its mask IoU drops from 0.474 to 0.433, but the repair scores the same (20.43 against 20.45 dB).

**Sepia tint kept** (notebook 03, section 16.13): after repair and colorization, keeping the tint gives the same scores as the earlier gray output (PSNR 22.01 against 22.02 dB on 292 gray and sepia test photos).

</details>

## Try it

**In Colab** (recommended): open any notebook in `notebooks/` in Google Colab with a GPU runtime and run all cells. The first cell clones this repository and installs what it needs.

**The app, locally:**

```bash
pip install -r app/requirements.txt
python app/app.py
```

The first run downloads about 1.7 GB of model weights (LaMa, DDColor, Real-ESRGAN, GFPGAN). On Python 3.13, `basicsr` needs a one-line patch to install; notebook 03, section 16.1 shows it.

**Tests:** `python -m pytest tests -q` (no GPU or weights needed).

## Repository

```
notebooks/   one Colab notebook per stage
  01_data_and_preprocessing   02_damage_detection   03_repair
  04_colorization             05_enhancement        06_pipeline_and_evaluation
src/         shared code: models, repair stage, metrics, data loaders
app/         Gradio app (app.py) and the pipeline function it shares with the notebooks
tests/       pytest checks
results/     figures and metric tables
models/      trained checkpoints
```

## Data

| Dataset | What | Used for |
|---|---|---|
| [OpenPhoto Restore](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset) | 5,000 clean / damaged photo pairs | Training and testing the repair |
| [ARTeFACT](https://huggingface.co/datasets/danielaivanova/damaged-media) | 418 real damaged items (photographs, prints, paintings, textiles) with damage masks | Training and testing the damage detector |
| [Real film scans](https://doi.org/10.6084/m9.figshare.21803304) | 44 damaged 4K scans with expert restorations | Real-world test set |
| [humanface8000](https://www.kaggle.com/datasets/bharatadhikari/humanface8000) | 8,000 face pairs | Face enhancement |

Datasets are downloaded at run time into `data/` and are not committed.

## Team

| Member | Responsible for |
|---|---|
| N L N Sai Krishna Akula | Preprocessing, damage detection, report |
| Ashok Bhairwal | Colorization, enhancement, Gradio app |
| Diaesh Antony | Repair, OpenCV baseline, pipeline, presentation |

<details>
<summary><b>References</b></summary>

- Ivanova, D., et al. (2023). Simulating analogue film damage to analyse and improve artefact restoration on high-resolution scans. *Computer Graphics Forum*. https://doi.org/10.1111/cgf.14749
- Ivanova, D., et al. (2025). ARTeFACT: Benchmarking segmentation models on diverse analogue media damage. *WACV 2025*. https://doi.org/10.1109/wacv61041.2025.00723
- Kang, X., et al. (2023). DDColor: Towards photo-realistic image colorization via dual decoders. *ICCV 2023*. https://doi.org/10.1109/iccv51070.2023.00037
- Suvorov, R., et al. (2022). Resolution-robust large mask inpainting with Fourier convolutions. *WACV 2022*. https://doi.org/10.1109/wacv51458.2022.00323
- Telea, A. (2004). An image inpainting technique based on the fast marching method. *Journal of Graphics Tools*, 9(1).
- Wan, Z., et al. (2020). Bringing old photos back to life. *CVPR 2020*.
- Wan, Z., et al. (2022). Old photo restoration via deep latent space translation. *IEEE TPAMI*. https://doi.org/10.1109/tpami.2022.3163183
- Wang, X., et al. (2021). Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data. *ICCVW 2021*. https://doi.org/10.1109/iccvw54120.2021.00217
- Wang, X., et al. (2021). Towards real-world blind face restoration with generative facial prior. *CVPR 2021*. https://doi.org/10.1109/cvpr46437.2021.00905

</details>
