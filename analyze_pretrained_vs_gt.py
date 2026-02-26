import os
import sys
import torch
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert
import cv2

# Add parent directory to path to import trained_model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from trained_model import FlexSANet2D_Poly_MultiScale
except ImportError:
    print("Could not import trained_model. Make sure it exists in parent directory.")
    sys.exit(1)

# Config
DATA_DIR = r"c:\Users\researcher\Desktop\rl_miccai\training_data"
MODEL_PATH = r"c:\Users\researcher\Desktop\rl_miccai\best_model.pth"
OUTPUT_DIR = r"c:\Users\researcher\Desktop\rl_miccai\coeff_analysis\pretrained_analysis"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Preprocessing Function (from dataset.py)
def preprocess_for_model(rf_data):
    if rf_data.shape[0] != 32:
        rf_t = rf_data.T # (32, Nt)
    else:
        rf_t = rf_data
        
    analytic_signal = hilbert(rf_t, axis=1)
    envelope = np.abs(analytic_signal)
    phase = np.angle(analytic_signal)
    
    target_size = (2120, 32) # w, h (cv2 uses w, h) -> becomes (32, 2120)
    # Note: cv2.resize expects (width, height). 
    # Original code: envelope = cv2.resize(envelope, target_size)
    # If envelope is (32, Nt), resizing to (2120, 32) means output shape (32, 2120)
    
    envelope = cv2.resize(envelope, target_size)
    phase = cv2.resize(phase, target_size)
    
    input_np = np.stack([envelope, phase], axis=0) # (2, 32, 2120)
    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0)

# Normalization Constants (Provided by User)
COEFF_MIN = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
COEFF_MAX = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])

def denormalize(coeffs_norm):
    """
    Denormalize from [0, 1] back to original range.
    coeffs_norm: (4,) or (N, 4)
    """
    return coeffs_norm * (COEFF_MAX - COEFF_MIN) + COEFF_MIN

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Model
    print(f"Loading model from {MODEL_PATH}...")
    model = FlexSANet2D_Poly_MultiScale().to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Lists to store differences
    diffs = [] # List of (4,) arrays
    gt_list = []
    pred_list = []
    
    h5_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.h5')]
    print(f"Found {len(h5_files)} files.")

    for idx, fname in enumerate(h5_files):
        if idx % 50 == 0:
            print(f"Processing {idx}/{len(h5_files)}...")
            
        fpath = os.path.join(DATA_DIR, fname)
        try:
            with h5py.File(fpath, 'r') as f:
                # GT Coeffs
                gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
                
                # RF Data
                raw_data = f['Data']['RF_raw_flex'][:]
                
                # Predict
                input_tensor = preprocess_for_model(raw_data).to(device)
                with torch.no_grad():
                    pred_norm = model(input_tensor).cpu().numpy().flatten()
                
                # Denormalize
                pred_coeffs = denormalize(pred_norm)
                
                # Difference
                diff = pred_coeffs - gt_coeffs
                
                diffs.append(diff)
                gt_list.append(gt_coeffs)
                pred_list.append(pred_coeffs)
                
        except Exception as e:
            print(f"Error reading {fname}: {e}")

    diffs = np.array(diffs) # (N, 4)
    gt_list = np.array(gt_list)
    pred_list = np.array(pred_list)
    
    # Save Report
    report_path = os.path.join(OUTPUT_DIR, "analysis_report.txt")
    with open(report_path, 'w') as f:
        f.write("Pretrained Model vs GT Analysis\n")
        f.write("===============================\n")
        f.write(f"Total Samples: {len(diffs)}\n\n")
        
        coeffs = ['a0 (Cubic)', 'a1 (Quad)', 'a2 (Linear)', 'a3 (Offset)']
        for i in range(4):
            d = diffs[:, i]
            mae = np.mean(np.abs(d))
            mse = np.mean(d**2)
            bias = np.mean(d)
            std = np.std(d)
            
            f.write(f"Coefficient {coeffs[i]}:\n")
            f.write(f"  Mean Error (Bias): {bias:.6f}\n")
            f.write(f"  MAE: {mae:.6f}\n")
            f.write(f"  Std Dev: {std:.6f}\n")
            f.write(f"  Min Error: {np.min(d):.6f}\n")
            f.write(f"  Max Error: {np.max(d):.6f}\n")
            
            f.write("\n  Sample Predictions (First 20):\n")
            f.write(f"    {'Index':<6} | {'GT':<12} | {'Pred':<12} | {'Diff':<12}\n")
            f.write("    " + "-"*46 + "\n")
            for k in range(min(20, len(d))):
                f.write(f"    {k:<6} | {gt_list[k, i]:<12.6f} | {pred_list[k, i]:<12.6f} | {d[k]:<12.6f}\n")
            f.write("\n")

    print(f"Saved stats to {report_path}")

    # Plot Distributions
    plt.figure(figsize=(15, 10))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.hist(diffs[:, i], bins=50, color='blue', alpha=0.7)
        plt.title(f"Error Distribution: {coeffs[i]}")
        plt.xlabel("Prediction Error (Pred - GT)")
        plt.ylabel("Count")
        plt.grid(True, alpha=0.3)
        
        # Add stats to plot
        mean_err = np.mean(diffs[:, i])
        std_err = np.std(diffs[:, i])
        plt.axvline(mean_err, color='red', linestyle='dashed', linewidth=1, label=f'Mean: {mean_err:.2e}')
        plt.legend()
        
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "error_distributions.png")
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

    # Plot Scatter (GT vs Pred)
    plt.figure(figsize=(15, 10))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.scatter(gt_list[:, i], pred_list[:, i], alpha=0.1, s=1)
        
        # Identity line
        min_val = min(np.min(gt_list[:, i]), np.min(pred_list[:, i]))
        max_val = max(np.max(gt_list[:, i]), np.max(pred_list[:, i]))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        plt.title(f"GT vs Pred: {coeffs[i]}")
        plt.xlabel("Ground Truth")
        plt.ylabel("Predicted")
        plt.grid(True, alpha=0.3)
        
    plt.tight_layout()
    scatter_path = os.path.join(OUTPUT_DIR, "gt_vs_pred_scatter.png")
    plt.savefig(scatter_path)
    print(f"Saved scatter plot to {scatter_path}")

if __name__ == "__main__":
    main()
