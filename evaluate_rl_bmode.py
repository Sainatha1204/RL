import os

# FIX for CuPy NVRTC Error (must be before other imports)
cuda_path = r"C:\anaconda3\envs\usbeam"
if os.path.exists(cuda_path):
    os.environ["CUDA_PATH"] = cuda_path
    bin_path = os.path.join(cuda_path, "bin")
    if bin_path not in os.environ["PATH"]:
        os.environ["PATH"] = bin_path + ";" + os.environ["PATH"]

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from scipy.signal import hilbert
import os
import h5py
import cupy as cp
import torch
import numpy as np
import matplotlib.pyplot as plt
import traceback

try:
    from ultraspy.probes.factory import build_probe_from_geometry
    from ultraspy.beamformers.das import DelayAndSum
    from ultraspy.scan import GridScan
    import ultraspy.utils as _u, types
    if not hasattr(_u, "gpu_utils"): _u.gpu_utils = types.SimpleNamespace(asnumpy=cp.asnumpy)
    print("Ultraspy imports successful.")
except ImportError as e:
    print(f"Ultraspy import failed: {e}")
    # Fallbacks to prevent crash before execution check
    build_probe_from_geometry = None
    DelayAndSum = None
    GridScan = None


import rl_config
from rl_agent import DQNAgent
from trained_model import FlexSANet2D_Poly_MultiScale
from beamforming_utils import run_das_beamformer, calculate_geometry

# Configuration
EVAL_DATA_DIR = r"c:/Users/researcher/Desktop/rl_miccai/evaluation_data"
RESULTS_DIR = r"c:/Users/researcher/Desktop/rl_miccai/evaluation_results_bmode"
BASE_MODEL_PATH = r"c:/Users/researcher/Desktop/rl_miccai/best_model.pth"
RL_POLICY_PATH = r"c:/Users/researcher/Desktop/rl_miccai/rl_policy_net_cnn.pth"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def preprocess_for_base_model(rf_data):
    """
    Preprocess RF data for the Base Coeff Prediction Model.
    Input: (Nt, 32)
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
    input_np = np.stack([envelope, phase], axis=0)
    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0)

def beamform_state(rf_data, coeffs_raw, fs, fc):
    """
    Beamform the image and return as (1, 500, 500) normalized state.
    """
    # 1. Calc Geometry
    xm, zm = calculate_geometry(coeffs_raw, device=device)
    
    # 2. Beamform
    # rf_data is (Nt, 32), we need to pass it properly
    # beamforming_utils expects (1, 32, Nt) or handles it.
    # We pass raw numpy array
    env, _ = run_das_beamformer(rf_data, xm[0], zm[0], fs, fc, 
                                grid_size=(rl_config.IMG_WIDTH, rl_config.IMG_HEIGHT))
                                
    # 3. Normalize
    env_min = env.min()
    env_max = env.max()
    if env_max - env_min > 1e-8:
        env_norm = (env - env_min) / (env_max - env_min)
    else:
        env_norm = env
        
    return env_norm[np.newaxis, :, :] # (1, H, W)

def denormalize_coeffs(coeffs_norm):
    """
    Apply if you ever need to go Norm -> Raw. 
    But Base model returns RAW coeffs directly, so this might not be needed
    unless we decide to work in normalized space.
    Current flow: Base Model -> Raw -> RL Action -> Raw Update.
    """
    pass

def evaluate_single_file(file_path, base_model, agent):
    filename = os.path.basename(file_path)
    print(f"\nProcessing {filename}...")
    
    with h5py.File(file_path, 'r') as f:
        # Load Data
        gt_coeffs = torch.tensor(f['Probe']['poly_coeffs'][:].flatten(), dtype=torch.float32).to(device)
        rf_data = f['Data']['RF_raw_flex'][:] # (Nt, 32)
        
        # Handle Parameters
        if 'Simulation' in f:
            fs = f['Simulation']['fs'][()] if 'fs' in f['Simulation'] else 40e6
            fc = f['Simulation']['fc'][()] if 'fc' in f['Simulation'] else 5e6
        else:
            fs = 40e6
            fc = 5e6
        
        # Scalar check
        if isinstance(fs, np.ndarray): fs = fs.item()
        if isinstance(fc, np.ndarray): fc = fc.item()
        if fs < 1e5: fs *= 1e6
        if fc < 1e5: fc *= 1e6
            
    # 1. Base Model Prediction (Initial State)
    input_tensor = preprocess_for_base_model(rf_data).to(device)
    with torch.no_grad():
        initial_coeffs_norm = base_model(input_tensor).squeeze(0)
    
    # Denormalize -> Raw
    min_vals = torch.tensor(rl_config.COEFF_MIN, dtype=torch.float32).to(device)
    max_vals = torch.tensor(rl_config.COEFF_MAX, dtype=torch.float32).to(device)
    initial_coeffs_raw = initial_coeffs_norm * (max_vals - min_vals) + min_vals
    
    current_coeffs_raw = initial_coeffs_raw.clone()
    
    # 2. RL Loop
    print("  Starting RL Refinement...")
    for step in range(rl_config.MAX_STEPS_PER_EPISODE):
        # A. Beamform to get State
        # Ensure coeffs are tensor on correct device
        if not isinstance(current_coeffs_raw, torch.Tensor):
            current_coeffs_raw = torch.tensor(current_coeffs_raw, dtype=torch.float32).to(device)
            
        state_np = beamform_state(rf_data, current_coeffs_raw, fs, fc)
        
        # B. Agent Action
        action = agent.act(state_np) # Epsilon should be 0 (inference)
        
        # C. Apply Action
        if action != rl_config.NO_CHANGE_ACTION:
            act_info = rl_config.ACTION_STEPS[action]
            idx = act_info['index']
            change = act_info['change']
            current_coeffs_raw[idx] += change
            
            # Clip
            min_vals = torch.tensor(rl_config.COEFF_MIN, device=device)
            max_vals = torch.tensor(rl_config.COEFF_MAX, device=device)
            current_coeffs_raw = torch.max(torch.min(current_coeffs_raw, max_vals), min_vals)
            
            print(f"    Step {step+1}: Act {action} (Coeff {idx} += {change})")
        else:
            print(f"    Step {step+1}: No Change")
            
    final_coeffs_raw = current_coeffs_raw
    
    # 3. Visualization
    plot_comparison(filename, gt_coeffs, initial_coeffs_raw, final_coeffs_raw)

def plot_comparison(filename, gt_coeffs, initial_coeffs, final_coeffs):
    # Calculate geometries (in mm)
    xm_gt, zm_gt = calculate_geometry(gt_coeffs, device=device)
    xm_init, zm_init = calculate_geometry(initial_coeffs, device=device)
    xm_final, zm_final = calculate_geometry(final_coeffs, device=device)
    
    # Convert XM to mm (ZM already returned in meters, convert to mm)
    xm_gt = xm_gt[0] * 1000; zm_gt = zm_gt[0] * 1000
    xm_init = xm_init[0] * 1000; zm_init = zm_init[0] * 1000
    xm_final = xm_final[0] * 1000; zm_final = zm_final[0] * 1000
    
    # Plot
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Geometry Refinement: {filename}', fontsize=16)
    
    # 1. Ground Truth
    axs[0, 0].plot(xm_gt, zm_gt, 'k-', linewidth=2, label='GT')
    axs[0, 0].set_title('Original Geometry (GT)')
    axs[0, 0].set_ylabel('Axial Depth (mm)')
    axs[0, 0].invert_yaxis()
    axs[0, 0].grid(True, alpha=0.3)
    
    # 2. Initial Prediction
    axs[0, 1].plot(xm_init, zm_init, 'b--', linewidth=2, label='Initial Pred')
    axs[0, 1].set_title('Predicted by Pretrained Model')
    axs[0, 1].invert_yaxis()
    axs[0, 1].grid(True, alpha=0.3)
    
    # 3. RL Refined
    axs[1, 0].plot(xm_final, zm_final, 'r-', linewidth=2, label='RL Refined')
    axs[1, 0].set_title('Geometry by RL')
    axs[1, 0].set_ylabel('Axial Depth (mm)')
    axs[1, 0].set_xlabel('Lateral Position (mm)')
    axs[1, 0].invert_yaxis()
    axs[1, 0].grid(True, alpha=0.3)
    
    # 4. Overlay
    axs[1, 1].plot(xm_gt, zm_gt, 'k-', linewidth=2, label='GT')
    axs[1, 1].plot(xm_init, zm_init, 'b--', linewidth=2, label='Initial')
    axs[1, 1].plot(xm_final, zm_final, 'r-', linewidth=2, label='RL Refined')
    axs[1, 1].set_title('Overlay Comparison')
    axs[1, 1].set_xlabel('Lateral Position (mm)')
    axs[1, 1].invert_yaxis()
    axs[1, 1].grid(True, alpha=0.3)
    axs[1, 1].legend()
    
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, filename.replace('.h5', '_bmode_eval.png'))
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved figure to {out_path}")

def main():
    ensure_dir(RESULTS_DIR)
    
    # Load Models
    print("Loading Models...")
    base_model = FlexSANet2D_Poly_MultiScale().to(device)
    base_model.load_state_dict(torch.load(BASE_MODEL_PATH, map_location=device), strict=False)
    base_model.eval()
    
    agent = DQNAgent(action_dim=rl_config.NUM_ACTIONS)
    agent.policy_net.load_state_dict(torch.load(RL_POLICY_PATH, map_location=device))
    agent.policy_net.eval()
    agent.epsilon = 0.0 # Strict greedy policy for evaluation
    
    # Get Files
    all_files = [f for f in os.listdir(EVAL_DATA_DIR) if f.endswith('.h5')]
    all_files.sort()
    target_files = all_files[:10]
    
    print(f"Found {len(all_files)} files. Evaluating first {len(target_files)}: {target_files}")
    
    for fname in target_files:
        fpath = os.path.join(EVAL_DATA_DIR, fname)
        try:
            evaluate_single_file(fpath, base_model, agent)
        except Exception as e:
            print(f"FAILED to process {fname}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
