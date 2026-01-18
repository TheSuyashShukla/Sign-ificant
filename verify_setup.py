import os
import sys

def verify():
    print("Verifying Project Structure...")
    
    # Check directories
    required_dirs = ["dataset", "Models", "src"]
    for d in required_dirs:
        if os.path.exists(d):
            print(f"[OK] Directory '{d}' exists.")
        else:
            print(f"[FAIL] Directory '{d}' missing.")
            
    # Check imports
    print("\nVerifying Imports...")
    try:
        from src.collector import DataCollector
        print("[OK] src.collector imported.")
    except Exception as e:
        print(f"[FAIL] src.collector import failed: {e}")

    try:
        from src.trainer import ModelTrainer
        print("[OK] src.trainer imported.")
    except Exception as e:
        print(f"[FAIL] src.trainer import failed: {e}")

    try:
        from src.predictor import SignPredictor
        print("[OK] src.predictor imported.")
    except Exception as e:
        print(f"[FAIL] src.predictor import failed: {e}")
        
    print("\nVerification Complete.")

if __name__ == "__main__":
    verify()
