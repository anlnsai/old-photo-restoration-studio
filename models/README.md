# Models

Trained checkpoints used by the notebooks and the app. Pretrained third-party weights (LaMa, DDColor, Real-ESRGAN, GFPGAN) are downloaded on first use and are not committed.

| File | Stage | Description | Notebook |
|---|---|---|---|
| `damage_detection_unet_real.pt` | Detect | U-Net fine-tuned on OpenPhoto and real damage (ARTeFACT), threshold 0.6. **Default detector** | 03 |
| `damage_detection_unet_openphoto.pt` | Detect | U-Net fine-tuned on OpenPhoto, threshold 0.7 | 03 |
| `damage_detection_unet.pt` | Detect | Original U-Net trained on synthetic damage and ARTeFACT (1.95 M parameters) | 02 |
| `repair_tone_curve.pt` | Repair | Tone-correction CNN that predicts a 16-knot brightness curve for gray and sepia photos | 03 |
| `repair_wan_mapping_finetuned.part1of2.pt`, `.part2of2.pt` | Repair (baseline) | Wan et al. (2020) mapping network fine-tuned on OpenPhoto, split in two to stay under GitHub's 100 MB limit | 03 |

The SIGGRAPH17 colorizer compared in notebook 04 (`siggraph17-df00044c.pth`, 137 MB) is not committed; download it from `https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth` into this folder.

Training details and results for each checkpoint are in the notebook listed and in the final report.
