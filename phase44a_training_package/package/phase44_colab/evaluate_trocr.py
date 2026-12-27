import os
import argparse
from dataset_loader import load_trocr_dataset
from metrics import evaluate_predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    
    print("=== TrOCR Evaluation Script Initialized ===")
    print(f"Test Manifest: {args.test_manifest}")
    print(f"Checkpoint: {args.checkpoint}")

if __name__ == "__main__":
    main()
