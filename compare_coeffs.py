
import os
import random
import h5py
import numpy as np
import torch
import cv2
from scipy.signal import hilbert
from trained_model import FlexSANet2D_Poly_MultiScale

# Set seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

DATA_DIR = 'evalution_data'
MODEL_PATH = 'best_model.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def preprocess_rf(rf_data):
    """
    Same preprocessing as other scripts. STRICT RESIZE to (32, 2120).
    """
    analytic_signal = hilbert(rf_data, axis=1)
    envelope = np.abs(analytic_signal)
    phase = np.angle(analytic_signal)
    
    target_size = (2120, 32)
    envelope = cv2.resize(envelope, target_size)
    phase = cv2.resize(phase, target_size)
    
    input_np = np.stack([envelope, phase], axis=0)
    
    env_min, env_max = input_np[0].min(), input_np[0].max()
    if env_max - env_min > 1e-8:
        input_np[0] = (input_np[0] - env_min) / (env_max - env_min)
        
    input_np[1] = input_np[1] / np.pi 
    
    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0)

def compare(file_path, model):
    filename = os.path.basename(file_path)
    print(f"\n--- {filename} ---")
    
    try:
        with h5py.File(file_path, 'r') as f:
            gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
            rf_data = f['Data']['RF_raw_flex'][:]
            
        input_tensor = preprocess_rf(rf_data).to(device)
        
        with torch.no_grad():
            pred_coeffs = model(input_tensor).cpu().numpy().flatten()
            
        print(f"GT Coeffs:   {gt_coeffs}")
        print(f"Pred Coeffs: {pred_coeffs}")
        print(f"Difference:  {pred_coeffs - gt_coeffs}")
        
    except Exception as e:
        print(f"Error: {e}")

def main():
    print(f"Loading model from {MODEL_PATH}...")
    model = FlexSANet2D_Poly_MultiScale().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    model.eval()
    
    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.h5')]
    selected = random.sample(all_files, 5)
    
    for fname in selected:
        compare(os.path.join(DATA_DIR, fname), model)

if __name__ == "__main__":
    main()
