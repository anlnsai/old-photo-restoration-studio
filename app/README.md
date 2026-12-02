# app

Gradio demo for Hugging Face Spaces: upload a photo, choose the stages to run, compare every step, download the result.

| File | Contents |
|---|---|
| `app.py` | Gradio interface: upload with a brush to paint over tears and cracks (painted damage is always repaired), stage checkboxes, *fix fading* and *repair every detected region* options, face-restoration strength slider, stage-by-stage gallery, log of what ran, download button |
| `pipeline.py` | `Pipeline.run()` / `run_pipeline()`: runs detect, repair, colorize, enhance in order and returns every intermediate image plus a log. Also `prepare_image()` (EXIF rotation, alpha flattened on white, RGB) |
| `requirements.txt` | Packages shared by Spaces and the Colab notebooks (lower bounds for now; freeze after the first full Colab run) |

The stage code is in `src/`:

| Stage | Module | Owner |
|---|---|---|
| Detect + repair (Stage 3) | `src/stage3.py` assembles `src/damage_detection.py`, `src/tone.py`, `src/inpaint.py` | Sai Krishna, Diaesh |
| Colorize | `src/colorization.py` | Ashok |
| Enhance | `src/enhancement.py` | Ashok |
| Metrics | `src/metrics.py` | shared |

**Order and hand-over:** detect -> repair -> colorize -> enhance. Each stage receives the previous stage's output. Stage 3 returns a color photo changed only where it is damaged, or a repaired gray or sepia photo that keeps its own tint (the repair never turns a photo gray). The pipeline passes the repair stage's color class of the original photo to colorization, which colors only gray and sepia photos; enhancement upscales the result and keeps the colors it receives.

Any stage can be replaced by an object with `predict(image) -> mask` (detector) or `restore(image, mask) -> image` (repair). A stage that fails to load (missing package or weights) is skipped and the reason is shown in the log.

First use downloads about 200 MB of LaMa weights (Stage 3) plus the Real-ESRGAN, GFPGAN and DDColor weights.

Run locally: `python app/app.py`.
