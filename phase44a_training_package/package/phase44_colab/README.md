# Phase 44 Colab Training Package

This package contains all reproducible scripts, configs, and executable Jupyter Notebook cells for training TrOCR on Google Colab GPU runtimes.

## Contents
- `phase44_trocr_colab.ipynb`: Complete executable training notebook.
- `train_trocr.py`: PyTorch HuggingFace Seq2SeqTrainer training entrypoint.
- `evaluate_trocr.py`: Evaluation pipeline.
- `dataset_loader.py`: Dataset manifest parsing utilities.
- `metrics.py`: CER, WER, and exact match evaluation functions.
- `error_analysis.py`: Error categorization utilities.
- `requirements.txt`: Python package dependencies.
