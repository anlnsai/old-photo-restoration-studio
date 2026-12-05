# Old Photo Restoration Studio

Upload a scratched, dusty or faded photo. The pipeline finds the damage, repairs it, colorizes it and sharpens it, showing every step side by side.

**AAI-521 Applied Computer Vision for AI** · University of San Diego, MS Applied AI · final submission **Dec 7, 2026** · [Design document](https://docs.google.com/document/d/1BthOZSz6qmEfQ5B_y1QgVHVGNM1ZIqOb6d503z2xINA/edit?tab=t.0)

## Presentation video

[![Watch the final presentation on YouTube](presentation/presentation_video_thumbnail.jpg)](https://youtu.be/06945X9WQnw)

Final presentation (12 minutes) on YouTube: [youtu.be/06945X9WQnw](https://youtu.be/06945X9WQnw). Slides and video files are in [`presentation/`](presentation/).

## Video walkthrough

https://github.com/user-attachments/assets/81f2904f-dc13-4621-9119-1d64d47a02de

![Damaged test photos (top) and the pipeline's output (bottom): scratches and cracks removed, colors added, 4x sharper](results/figures/pipeline_examples.png)
<sub>OpenPhoto test photos before (top) and after all four stages (bottom). These are best cases chosen by a fixed rule (every stage clearly helped) and checked by eye, not typical results; the colors are a plausible guess. Averages over all test photos are below.</sub>

## How it works

| # | Stage | Model | What it does |
|---|---|---|---|
| 1 | Detect damage | U-Net, fine-tuned on OpenPhoto and on real damage (ARTeFACT) | Finds scratches, dust, cracks and tears |
| 2 | Repair | Learned tone correction + LaMa inpainting | Fills the detected damage and anything painted over in the app; corrects fading on gray and sepia photos |
| 3 | Colorize | DDColor `ddcolor_artistic`, half strength (chosen over `ddcolor_modelscope` and `SIGGRAPH17` in notebook 04) | Colorizes every photo, color photos included |
| 4 | Enhance | Real-ESRGAN + GFPGAN | 4× upscaling and face restoration, keeping the colors it receives |

**The repair never changes a photo's colors; the colorizer colors every photo.** The repair changes a color photo only where it is damaged (every other pixel comes back exactly as it was, and a test checks this), and gray and sepia photos keep their own tint. The colorizer then colors every photo: a color photo gets new colors predicted from its lightness. Enhancement keeps the colors it receives and adds only fine detail. The app and the notebooks use the same models and settings; the app's *Models* panel lists them.

**Tears and large cracks: paint over them.** The photo in the app has a brush; whatever you paint is always repaired, completely, on any photo. Trained on real damage, the detector finds 15% to 22% of the hand-marked tears and losses on held-out real photos (about 6% before), and on real color scans many of its large detections are edges and text, so large detected regions are skipped on color photos unless marked. Two more options: *fix fading* (also corrects fading on color photos) and *repair large detected regions* on color photos.

## Results at a glance

On the 497 held-out OpenPhoto test photos (notebook 03) and 150 of them through colorization (notebook 04).

| Stage | Measure | Before | After |
|---|---|---|---|
| Repair | PSNR (luminance, dB) ↑ | 21.65 | **25.62** (+3.96, 95% CI +3.33 to +4.57) |
| Repair | PSNR inside the damage (dB) ↑ | 16.73 | **19.79** |
| Repair | LPIPS ↓ | 0.172 | **0.145** |
| Colorize | LPIPS against the color original ↓ | 0.329 (no color) | **0.306** (`ddcolor_artistic`) |
| Enhance (4×) | LPIPS ↓ | 0.323 | **0.299** |

- **The learned repair works on synthetic damage** and beats classical OpenCV repair and the Wan et al. (2020) restoration model (Table below). With *fix fading* on it reaches 28.48 dB.
- **Colorization helps on average, most on sepia photos** (LPIPS 0.312 → 0.262). On photos that were already in color, the new colors are about as close to the original as the photo's own (0.326 → 0.324). The colors are a plausible guess: colors that lightness does not reveal are not recovered, and no user study was run.
- **On real damage the detector is the main limit:** it finds 15% to 22% of the hand-marked damage on held-out real photos, so tears should be painted over in the app.

<details>
<summary><b>Detailed results</b></summary>

**Repair** (notebook 03, Table 2; 497 OpenPhoto test photos, luminance unless noted)

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | PSNR inside damage (dB) ↑ | RGB PSNR (dB) ↑ |
|---|---|---|---|---|---|
| Damaged input | 21.65 | 0.855 | 0.172 | 16.73 | 18.58 |
| Classical (OpenCV inpaint + denoise + contrast) | 20.12 | 0.825 | 0.225 | 16.00 | 17.83 |
| Wan et al. (2020), published weights | 21.77 | 0.806 | 0.209 | 17.06 | 18.68 |
| Wan et al., fine-tuned | 23.85 | 0.832 | 0.195 | 20.56 | 19.83 |
| Earlier repair (turned every photo gray) | 28.73 | 0.886 | **0.133** | **21.56** | **21.96** |
| **Our repair (default)** | 25.62 | 0.885 | 0.145 | 19.79 | 20.43 |
| Our repair, *fix fading* on | 28.48 | **0.890** | 0.139 | 20.83 | 21.73 |

The default leaves color photos untouched outside the damage, which costs PSNR on OpenPhoto's faded color photos; the earlier repair scored higher by turning every photo gray. By class, RGB PSNR rises from 18.52 to 21.59 dB on gray photos and from 17.66 to 20.93 dB on sepia photos; color photos stay at 19.2 dB, with 0% of pixels changed outside the damage.

**Damage detection on real damage** (notebook 03, Table 5; 42 held-out ARTeFACT items): the detector trained on real damage (the default, threshold 0.6) finds 15.3% of the large damage (6.5% before) with precision 0.30 (0.17), and 21.5% (6.4%) on the 8 held-out photographs. On OpenPhoto its mask IoU drops from 0.474 to 0.433.

**Colorization** (notebook 04; 150 OpenPhoto test photos, repaired by the default repair, every photo colorized)

| Colorizer | LPIPS ↓ | Delta E ↓ | Colorfulness |
|---|---|---|---|
| Repaired photo, no color | 0.329 | 13.36 | – |
| `ddcolor_modelscope` | 0.314 | 13.24 | 23.3 |
| **`ddcolor_artistic`** (selected) | **0.306** | 12.76 | 19.9 |
| `SIGGRAPH17` | 0.327 | **11.94** | 30.8 |

The selection rule (lowest mean LPIPS among colorizers that help; a tie, where the 95% bootstrap interval contains 0, goes to the one with more wins) picks `ddcolor_artistic`: 0.008 lower than `ddcolor_modelscope` (95% CI 0.003 to 0.014), best on 67 of 150 photos. At full strength DDColor is worse than no color, so it runs at half strength (`chroma_scale` 0.5).

**Enhancement** (notebook 05): on degraded 2× copies Real-ESRGAN lowers LPIPS from 0.292 (bicubic) to 0.203 on scenes and gains 0.44 dB PSNR; GFPGAN lowers LPIPS on all 7 face photos (0.204 → 0.196). In the full chain (30 photos, 4×) LPIPS falls from 0.323 to 0.299 and SSIM rises from 0.805 to 0.819 with the colors unchanged (Delta E 12.16 → 12.13). A 512 px photo takes 2 to 2.6 s on a T4.

**Whole pipeline** (notebook 06, every photo colorized with `ddcolor_artistic`): on 40 OpenPhoto test photos (scored in color) all stages together lower LPIPS from 0.280 to 0.239 (95% CI of the gain +0.007 to +0.077) and raise PSNR from 20.22 to 21.26 dB (gain not significant); repair alone gives the clearest PSNR gain, +1.33 dB (CI +0.31 to +2.40) (`results/tables/s6_pipeline_ablation.csv`). On all 44 real film scans the repair alone scores 38.1 dB against the expert restorations, below the damaged scan's 41.6 dB (better on 4 scans). The full pipeline scores 22.2 dB there, because colorizing every photo replaces the true colors of scans that are already in color (Delta E 0.44 after repair, 12.4 after colorization); this is the main limitation on real color photos (`results/tables/s6_film_scans_color_preserving_summary.csv`). A median 512 px photo takes 1.55 s on a Colab L4 GPU, two thirds of it in enhancement.

</details>

## Try it

**In Colab** (recommended): open any notebook in `notebooks/` in Google Colab with a GPU runtime and run all cells. The first cell clones this repository and installs what it needs.

**The app, locally:**

```bash
pip install -r app/requirements.txt
python app/app.py
```

The app has a light/dark switch, an optional brush for marking damage the detector misses, and 12 example photos from the OpenPhoto test set (`app/examples/`).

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
