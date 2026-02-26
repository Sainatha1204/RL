import os
import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from scipy.signal import hilbert
cuda_path = r"C:\anaconda3\envs\usbeam"
if os.path.exists(cuda_path):
    os.environ["CUDA_PATH"] = cuda_path
    bin_path = os.path.join(cuda_path, "bin")
    if bin_path not in os.environ["PATH"]:
        os.environ["PATH"] = bin_path + ";" + os.environ["PATH"]
from trained_model import FlexSANet2D_Poly_MultiScale
from beamforming_utils import calculate_geometry

# Configuration
DATA_DIR = r"c:/Users/researcher/Desktop/rl_miccai/evaluation_data"
MODEL_PATH = r"c:/Users/researcher/Desktop/rl_miccai/best_model.pth"
RESULTS_DIR = r"c:/Users/researcher/Desktop/rl_miccai/coeff_checks"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def preprocess_for_base_model(rf_data):
    """
    Preprocess RF data for the Base Coeff Prediction Model.
    Input: (Nt, 32) or (32, Nt)
    Output: (1, 2, 32, 2120) Tensor
    """
    # Ensure (32, Nt) for creating analytic signal along axis 1 (time)
    if rf_data.shape[0] != 32:
        rf_t = rf_data.T
    else:
        rf_t = rf_data
        
    analytic_signal = hilbert(rf_t, axis=1)
    envelope = np.abs(analytic_signal)
    phase = np.angle(analytic_signal)
    
    # Resize to model input size
    target_size = (2120, 32) # (W, H)
    envelope = cv2.resize(envelope, target_size)
    phase = cv2.resize(phase, target_size)
    
    # Stack channels
    input_np = np.stack([envelope, phase], axis=0) # (2, 32, 2120)
    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0)

def main():
    ensure_dir(RESULTS_DIR)
    
    # 1. Load Model
    print(f"Loading Model from {MODEL_PATH}...")
    model = FlexSANet2D_Poly_MultiScale().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    model.eval()
    
    # 2. Get First File
    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.h5')]
    if not all_files:
        print("No H5 files found.")
        return
        
    fname = all_files[0]
    fpath = os.path.join(DATA_DIR, fname)
    print(f"Processing {fname}...")
    
    with h5py.File(fpath, 'r') as f:
        # Load Data
        gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
        rf_data = f['Data']['RF_raw_flex'][:] 
        
    print(f"\nGround Truth Coeffs: {gt_coeffs}")
    
    # 3. Predict
    input_tensor = preprocess_for_base_model(rf_data).to(device)
    with torch.no_grad():
        pred_coeffs = model(input_tensor).squeeze(0).cpu().numpy()
        
    # Denormalization Constants
    COEFF_MIN = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
    COEFF_MAX = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])
    
    # Denormalize Predicted Coeffs (Assume Model Output is [0, 1])
    pred_coeffs_denorm = pred_coeffs * (COEFF_MAX - COEFF_MIN) + COEFF_MIN
    
    print(f"Pred (Norm):     {pred_coeffs}")
    print(f"Pred (Denorm):   {pred_coeffs_denorm}")
    print(f"GT (Raw):        {gt_coeffs}")
    
    mse = np.mean((pred_coeffs_denorm - gt_coeffs)**2)
    print(f"MSE (Denorm): {mse:.6f}")
    
    # 4. Calculate Geometry
    xm_gt, zm_gt = calculate_geometry(torch.tensor(gt_coeffs, dtype=torch.float32).to(device), device=device)
    xm_pred, zm_pred = calculate_geometry(torch.tensor(pred_coeffs_denorm, dtype=torch.float32).to(device), device=device)
    
    # Convert to mm
    xm_gt = xm_gt[0] * 1000; zm_gt = zm_gt[0] * 1000
    xm_pred = xm_pred[0] * 1000; zm_pred = zm_pred[0] * 1000
    
    # 5. Plot (2 Subplots)
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: GT
    axs[0].plot(xm_gt, zm_gt, 'k-', linewidth=2, label='Ground Truth')
    axs[0].set_title(f'Ground Truth Geometry\n{fname}')
    axs[0].set_xlabel('Lateral Position (mm)')
    axs[0].set_ylabel('Axial Depth (mm)')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    axs[0].invert_yaxis()
    
    # Plot 2: Predicted
    axs[1].plot(xm_pred, zm_pred, 'b--', linewidth=2, label='Predicted (Denorm)')
    # Overlay GT for comparison (optional but helpful)
    axs[1].plot(xm_gt, zm_gt, 'k:', alpha=0.5, label='GT Reference') 
    axs[1].set_title(f'Predicted Geometry\nMSE: {mse:.6f}')
    axs[1].set_xlabel('Lateral Position (mm)')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    axs[1].invert_yaxis()
    
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"{fname.replace('.h5', '')}_check_denorm.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")
    plt.close()

if __name__ == "__main__":
    main()
