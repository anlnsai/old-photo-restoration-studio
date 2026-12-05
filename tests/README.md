# Tests

Unit tests for the shared code. They need no GPU and no model weights.

```bash
python -m pytest tests -q
```

| File | Covers |
|---|---|
| `test_stage1_data.py` | Dataset classes and loaders |
| `test_stage2_damage_detection.py` | U-Net shapes, tiled prediction, detectors |
| `test_stage3_color_preserving.py` | Default repair: color photos unchanged outside the damage, tone correction rules |
| `test_stage3_chroma.py` | Keep-chroma repair (earlier version) |
| `test_colorization.py` | Color-class detection and colorization switches |
| `test_enhancement_helpers.py` | Output size cap and face size filter |
| `test_metrics.py` | PSNR, IoU, F1, SSIM, Delta E |
| `test_pipeline.py` | Stage order, switches, logging and hand-over between stages |
