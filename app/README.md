# app

Gradio app (Hugging Face Spaces or local): upload an old photo, restore it, compare before and after, download the result.

| File | Contents |
|---|---|
| `app.py` | The interface: a photo box (upload, paste, clear and replace), an optional *Mark damage* panel with a brush (painted tears and cracks are always repaired), a *Restore photo* button with a live progress bar under it (the current step, percent done and elapsed time; the bar learns how long each step takes on the machine), a before/after slider, every step side by side, a details tab with what each step did and the models loaded, a full-resolution download, and a light/dark switch that is remembered. Settings: which steps run, face restoration strength, *fix fading* and *repair large detected regions* on color photos. Example photos are in `examples/` |
| `pipeline.py` | `Pipeline.run()` / `run_pipeline()`: runs detect, repair, colorize, enhance in order and returns every intermediate image plus a log. `get_default_pipeline()` loads the same models and settings as the notebooks. Also `prepare_image()` (EXIF rotation, alpha flattened on white, RGB) |
| `requirements.txt` | Packages shared by Spaces and the Colab notebooks |

**Models** (the same as in notebooks 03 to 05; the *Models* panel in the app lists what was loaded):

| Step | Model | Weights |
|---|---|---|
| Detect damage | U-Net fine-tuned on OpenPhoto and real damage (ARTeFACT), threshold 0.6 | `models/damage_detection_unet_real.pt` (committed) |
| Repair | Tone-correction network (gray and sepia photos) + LaMa inpainting | `models/repair_tone_curve.pt` (committed); LaMa downloaded on first use |
| Colorize | DDColor `ddcolor_artistic`, half strength, every photo (selected in notebook 04) | Hugging Face `piddnad/ddcolor_artistic`, revision `aa10f72f`; the DDColor code is cloned next to the repository on first use |
| Enhance | Real-ESRGAN x4plus (4x) + GFPGAN v1.4 on faces, face weight 0.7 | downloaded into `models/` on first use (not committed) |

**Order and hand-over:** detect → repair → colorize → enhance. Each step receives the previous step's output. The repair never changes a photo's colors: a color photo is changed only where it is damaged, and a gray or sepia photo keeps its own tint. Every photo is then colorized, color photos included, and enhancement upscales the result and keeps the colors it receives. A step that fails to load (missing package or weights) is skipped and the reason is shown in the details tab.

**Run locally:** `pip install -r app/requirements.txt`, then `python app/app.py` (add `--share` in Colab for a public link). The first run downloads about 1.7 GB of weights.
