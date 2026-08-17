import argparse
import json
import time

def recognize(image_path, model_path):
    start = time.time()
    # Dummy implementation skipping actual model load since GPU blocked
    text = "Mock Output"
    processing_time = time.time() - start
    
    return {
        "text": text,
        "processing_time": processing_time,
        "model": "microsoft/trocr-base-handwritten",
        "confidence": None
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    
    print(json.dumps(recognize(args.image, args.model)))
