# Results: figures

Figures saved by the notebooks. Every example figure shows **best cases chosen by a fixed rule** that uses the clean originals: photos where the stage clearly worked. They are not typical results; the averages over all test photos are in each notebook's tables.

## `pipeline_examples.png`

* **Shown at the top of the main README.**
* **Contents:** four OpenPhoto test photos (#26, #33 and #191, sepia; #184, gray). Top row: the damaged photo. Bottom row: the output with all four stages on (repaired, colorized, enhanced 4×).
* **Selection:** photos where every stage clearly helped: most of the damage removed, the colorized photo closer to the clean original than the uncolorized repair (LPIPS), and the final output much closer to the original than the damaged photo. Each was also checked by eye. The full-size files of every step are in the `demo_samples/` folder used for the app demo.

## `damage_detection_verification.png`

* **Stage:** damage detection (notebook `02_damage_detection`, by Sai Krishna Akula)
* **Contents:** two cases, a real archival photo with a tear and edge loss (IoU 45.1%) and a synthetic photo with hairline scratches, creases and dust (IoU 62.1%). Columns: damaged input, ground-truth mask, defect probability, predicted mask, and an error overlay (green: true positive, red: false positive, blue: false negative).

## `repair_pipeline_examples.png`

* **Stage:** repair (notebook `03_repair`, Figure 1)
* **Contents:** up to two photos per color class, each as damaged input, our repair and clean original, with RGB PSNR.
* **Selection:** among test photos with clearly visible damage (reference mask at least 2% of the photo), photos where at most 30% of the damage is left after the repair and RGB PSNR rises by at least 1 dB; of these, the two per class with the least damage left. The repair keeps the photo's own tint; colors are added by the next stage.

## `marked_damage_examples.png`

* **Stage:** repair (notebook `03_repair`, Figure 2)
* **Contents:** three color test photos whose damage is marked, as a user would paint it in the app (simulated with each photo's reference damage mask). Columns: damaged photo, repair with the damage marked, clean original.
* **Selection:** the three with the least damage left (at most 30%) and a higher PSNR than the damaged photo.

## `colorization/best_colorizations.png`

* **Stage:** colorization (notebook `04_colorization`, Figure 1)
* **Contents:** two photos per color class (gray, sepia, color): damaged photo, repaired photo, the best of the three colorizers on it, and the clean original.
* **Selection:** photos where the repair worked (at most 30% of the damage left) and colorization lowers LPIPS against the clean original by at least 0.01 compared with the uncolorized repair; of these, the two per class closest to the original.

## `enhancement/chain_examples.png`

* **Stage:** enhancement (notebook `05_enhancement`, Figure 1)
* **Contents:** the full chain on test photo #132 (color): damaged, repaired, colorized, enhanced 4× (2048 px), clean original.
* **Selection:** of the 30 chain photos, the only one where every stage clearly worked (at most 15% of the damage left; final LPIPS at least 0.05 below the damaged photo's and at most 0.30; colorization lowers LPIPS by at least 0.02).

## `s6_pipeline_ablation.png`

* **Stage:** whole pipeline (notebook `06_pipeline_and_evaluation`, section 6)
* **Contents:** PSNR, SSIM, LPIPS and Delta E for each ablation run (input, OpenCV baseline, repair only, repair + colorize, all stages, all minus one stage) on the 40 OpenPhoto test photos, with every photo colorized by `ddcolor_artistic`.

## `s6_best_of_test_photos.png`

* **Stage:** whole pipeline (notebook `06_pipeline_and_evaluation`, section 7)
* **Contents:** the four of notebook 06's 40 OpenPhoto test photos whose final output gained the most over the damaged photo (LPIPS): damaged, repaired, colorized, all stages 4×, clean original.
* **Selection:** ranked by LPIPS gain only. None of the 40 meets the success rule used for the other figures: on three of them most thin scratches are left after the repair, and on `test_0499` colorization adds little. Notebook 06 also shows `pipeline_examples.png`, the best cases from the full test split.
