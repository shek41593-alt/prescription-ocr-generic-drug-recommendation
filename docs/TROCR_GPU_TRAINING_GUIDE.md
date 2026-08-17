# GPU Training Guide

1. Compress the project or export it to Google Colab environments.
2. Ensure you activate an NVIDIA GPU (T4 / A100).
3. Execute `notebooks/trocr_training.ipynb`.
4. Ensure the `recognition_manifest.csv` is correctly mounted. 
5. Outputs will automatically write to `models/checkpoints/` and `results/` metrics.
6. Retrieve `exports/trocr_best.zip` and move it to your local environment.
