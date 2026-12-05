# App

Gradio interface for the full restoration pipeline: upload a damaged photo, restore it, compare before and after, and download the result.

| File | Purpose |
|---|---|
| `app.py` | User interface: upload, optional damage brush, live progress, before/after slider, every step, download |
| `pipeline.py` | `Pipeline.run()`: detect → repair → colorize → enhance, shared with the notebooks |
| `requirements.txt` | Python dependencies |
| `examples/` | 12 test photos used as one-click examples |

## Models

| Step | Model |
|---|---|
| Detect | U-Net fine-tuned on OpenPhoto and ARTeFACT (`models/damage_detection_unet_real.pt`) |
| Repair | Tone-correction network (`models/repair_tone_curve.pt`) + LaMa |
| Colorize | DDColor `ddcolor_artistic`, half strength |
| Enhance | Real-ESRGAN x4plus + GFPGAN v1.4 |

## Run

```bash
pip install -r app/requirements.txt
python app/app.py            # add --share for a public link (e.g. in Colab)
```

The first run downloads about 1.7 GB of model weights. A GPU is recommended.
