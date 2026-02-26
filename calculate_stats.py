
import os
import h5py
import numpy as np
import glob

DATA_DIR = 'training_data' # Assuming stats should come from training data
EVAL_DIR = 'evalution_data'

def get_stats():
    # Collect all H5 files
    files = glob.glob(os.path.join(DATA_DIR, '*.h5'))
    # Also include evaluation data to ensure we cover the range if needed, 
    # though strictly ML stats usually come from training. 
    # Let's check if training_data exists, otherwise use evalution_data
    
    if not os.path.exists(DATA_DIR) or not files:
        print(f"Training data not found in {DATA_DIR}. Checking {EVAL_DIR}")
        files = glob.glob(os.path.join(EVAL_DIR, '*.h5'))
        
    if not files:
        print("No H5 files found.")
        return

    print(f"Calculating stats from {len(files)} files...")
    
    all_coeffs = []
    
    for fpath in files:
        try:
            with h5py.File(fpath, 'r') as f:
                coeffs = f['Probe']['poly_coeffs'][:].flatten()
                all_coeffs.append(coeffs)
        except Exception as e:
            print(f"Error reading {fpath}: {e}")
            
    all_coeffs = np.array(all_coeffs) # Shape (N, 4)
    
    min_vals = np.min(all_coeffs, axis=0)
    max_vals = np.max(all_coeffs, axis=0)
    
    print("\nCoefficient Statistics:")
    print(f"Min: {min_vals.tolist()}")
    print(f"Max: {max_vals.tolist()}")
    
    print("\nCopy these values to rl_config.py")

if __name__ == "__main__":
    get_stats()
