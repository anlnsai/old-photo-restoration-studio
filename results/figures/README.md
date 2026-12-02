# Results — Diagnostic Figures

This directory holds exported diagnostic visualizations, inference figures, and quantitative performance audits for the project.

## Catalog of Figures

### `damage_detection_verification.png`
* **Stage:** Stage 2 (Physical Damage Detection)
* **Resolution:** $2640 \times 1080$ (10-panel dual-case visual audit)
* **Contents:**
  * **Case A: Real Archival Physical Damage (`cljmrkz5p345z07clgeqi8bns.png`)**
    * 17th/18th-century historical scene with physical paper tear and canvas boundary loss.
    * Metrics: **$45.1\%$ IoU**, peak defect confidence **$1.00$**.
    * Demonstrates accurate real-world edge damage boundary detection with green True Positive alignment.
  * **Case B: Hairline Scratches, Creases & Particulate Dust (`synth_00004.png`)**
    * Dense defect network on vintage photographic emulsion.
    * Metrics: **$62.1\%$ IoU**, peak defect confidence **$1.00$**.
    * Demonstrates sub-millimeter hairline crack detection without false positive artifacts across smooth photographic regions.
* **Panel Columns:**
  1. Degraded Input Photo ($X$)
  2. Ground-Truth Damage Mask ($Y$)
  3. Continuous Defect Probability Heatmap ($\hat{P}$)
  4. Predicted Binary Damage Mask ($\hat{Y}$)
  5. Color-Coded Error Overlay (Green: True Positive, Red: False Positive, Blue: False Negative)

---

### `repair_verification.png`
* **Stage:** photo repair (notebook `03_repair`, section 12)
* **Contents:** 2 x 7 panels on test photos #251 and #143, two of the eight best-case photos in `repair_pipeline_examples.png`, both with large cracks. They were picked with the help of the clean originals, so they show a complete repair, not the typical result.
* **Masks:** the baselines use the notebook-02 detector masks, as in their test-set scores; our repair (the color-preserving default) runs its own OpenPhoto-adapted detector, whose mask is shown in the second column.
* **Numbers** (luminance PSNR vs the clean photo; whole image / inside the reference damage mask):

  | Photo | Damaged input | Classical | Pretrained Wan et al. | Fine-tuned Wan et al. | Our repair |
  |---|---|---|---|---|---|
  | #251 (8.0% masked) | 22.70 / 12.94 dB | 21.85 / 11.96 dB | 21.46 / 11.54 dB | 28.46 / 28.83 dB | 26.53 / 28.34 dB |
  | #143 (9.9% masked) | 16.61 / 15.35 dB | 19.93 / 13.86 dB | 20.07 / 9.72 dB | 26.30 / 23.63 dB | **30.92** / **27.54** dB |

* **Panel columns:** damaged input, mask our repair used, classical repair, pretrained Wan et al., fine-tuned Wan et al., our repair (adapted detector + tone correction + LaMa; gray photos stay gray, colorization comes next), clean original in color.

---

### `repair_pipeline_examples.png`
* **Stage:** photo repair (notebook `03_repair`, section 12)
* **Contents:** the eight test photos our repair (the color-preserving default) fixes most completely, each shown as damaged input, repaired photo and clean original, with whole-image luminance PSNR (test photos #205, #251, #311, #143, #286, #88, #159, #190; all gray or sepia).
* **Selection rule:** among the 274 test photos with clearly visible local damage (reference mask covering at least 2% of the photo), each photo is repaired, a reference damage mask is derived again from the repaired photo and the clean original, and the eight with the least damage left (2.5% to 13.4% of the input's) are shown. The rule uses the clean originals, so these are **best cases**, not typical results; across all 274 photos the median damage left by this measure is 89% of the input's (the measure also counts inpainted pixels that differ from the original texture, and color photos are left untouched outside small damage). The averages over all 497 test photos are in `results/tables/s7_color_preserving_summary_guard_color_only.csv`.

---

### `s7_color_preserving_openphoto.png` and `s7_color_preserving_film_scans.png`
* **Stage:** photo repair (notebook `03_repair`, section 16.8)
* **Contents:** the default repair on color photos. OpenPhoto: damaged photo, the pixels the repair changed, the default repair, the repair with *fix fading*, and the clean original. Held-out real film scans: damaged scan, the default repair, the expert restoration, and a zoom with the repaired pixels marked in red. Best cases chosen by a fixed rule in the notebook.

---

### `app_full_pipeline_examples.png`
* **Stage:** the whole app (`app/app.py`, all four stages), shown at the top of the main README
* **Contents:** input and app output for a gray OpenPhoto test photo with a crack (#251), a damaged sepia print and a color portrait print from ARTeFACT, and a held-out color film scan. Gray and sepia photos are repaired and colorized; color photos keep their colors and change only where damage was detected.

---

### `marked_damage_examples.png`
* **Stage:** photo repair (notebook `03_repair`, section 16.11)
* **Contents:** the automatic repair next to the repair with the damage marked, as a user would paint it in the app. Rows 1 to 3: OpenPhoto color test photos #409, #117 and #25 (the three with visible damage where marking gains most inside the damage; the reference mask stands in for the user's strokes). Row 4: a real damaged glass negative from ARTeFACT, marked with its hand-drawn tear, crack and loss annotation (no clean original exists). Columns: damaged photo, the pixels the automatic repair changed (red), the automatic result, the result with the damage marked, and the clean original (or the marked and detected damage in blue).
* **Reading it:** the size rule leaves the cracks on these color photos; once marked they are filled completely. Best cases, not typical results.

---

### `real_damage_detector_examples.png`
* **Stage:** damage detection (notebook `03_repair`, section 16.12)
* **Contents:** four held-out ARTeFACT photographs (the four with the most hand-marked damage among the 8 held-out photographs): the photo, the hand-marked damage (blue), the earlier OpenPhoto-adapted detector (red) and the detector fine-tuned on real damage (red), the current default.
* **Reading it:** the new detector finds more of the torn edges, the scratch across the boy's face and the creases on the card, and also flags parts of the clothing that are not damage.
