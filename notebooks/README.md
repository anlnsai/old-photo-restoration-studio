# Notebooks

One Google Colab notebook per pipeline stage. Each notebook clones this repository and installs its dependencies in the first cell; run them with a GPU runtime.

| Notebook | Stage | Owner |
|---|---|---|
| `01_data_and_preprocessing/` | Data download, standardization and synthetic damage | Sai Krishna Akula |
| `02_damage_detection/` | U-Net damage detector | Sai Krishna Akula |
| `03_repair/` | Tone correction and LaMa inpainting | Diaesh Antony |
| `04_colorization/` | Colorizer comparison and selection | Ashok Bhairwal |
| `05_enhancement/` | Real-ESRGAN and GFPGAN | Ashok Bhairwal |
| `06_pipeline_and_evaluation/` | Full pipeline, ablation and real-world test | Diaesh Antony, Ashok Bhairwal |

Tables and figures are saved to `results/`.
