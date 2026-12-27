import os
import sys

def main():
    print("============================================================")
    print("KAGGLE ENVIRONMENT")
    print("============================================================")
    
    # Check pandas
    try:
        import pandas as pd
        print("Pandas: PASS")
    except ImportError:
        print("Pandas: FAIL (needs 'pip install pandas')")
        
    # Check numpy
    try:
        import numpy as np
        print("Numpy: PASS")
    except ImportError:
        print("Numpy: FAIL (needs 'pip install numpy')")
        
    # Check kaggle & authentication
    try:
        import kaggle
        print("Kaggle package: PASS")
        kaggle.api.authenticate()
        print("Authentication: PASS")
    except ImportError:
        print("Kaggle package: FAIL (needs 'pip install kaggle')")
        return
    except OSError as e:
        print("Kaggle package: PASS")
        print("Authentication: FAIL")
        print("Kaggle authentication is required for Phase 9B.")
        return
    except Exception as e:
        print("Kaggle package: PASS")
        print("Authentication: FAIL")
        print("Kaggle authentication is required for Phase 9B.")
        return
        
    print("============================================================")

if __name__ == "__main__":
    main()
