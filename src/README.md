# Source

Shared Python code used by the notebooks, the app and the tests.

| Module | Stage | Purpose |
|---|---|---|
| `damage_detection.py` | Detect | U-Net damage detector and the classical OpenCV detector |
| `detector_finetune.py` | Detect | Fine-tuning the detector on OpenPhoto and real damage |
| `reference_masks.py` | Detect | Reference damage masks derived from OpenPhoto image pairs |
| `stage3.py` | Repair | Loads the default repair pipeline (`load_repair_pipeline`) |
| `tone.py` | Repair | Tone-correction network for faded gray and sepia photos |
| `inpaint.py` | Repair | LaMa inpainting and the full repair pipeline |
| `repair.py` | Repair | Baselines: classical OpenCV repair and Wan et al. (2020) |
| `colorization.py` | Colorize | DDColor colorizer and color-class detection |
| `colorization_SIGGRAPH17.py` | Colorize | SIGGRAPH17 colorizer used as a comparison |
| `enhancement.py` | Enhance | Real-ESRGAN upscaling and GFPGAN face restoration |
| `metrics.py` | All | PSNR, SSIM, LPIPS, Delta E, IoU and F1 |
| `gpu.py` | All | GPU memory helpers |
| `dataloader.py` | Data | Re-exports the dataset classes from `data/` |
| `data/` | Data | Dataset loaders: OpenPhoto Restore, ARTeFACT and PyTorch datasets |
