
import os
import random
import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from scipy.signal import hilbert
from collections import deque

import rl_config
from rl_agent import DQNAgent
from trained_model import FlexSANet2D_Poly_MultiScale

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

EVAL_DATA_DIR = 'evalution_data'
RESULTS_DIR = 'evaluation_results'
MODEL_PATH = 'best_model.pth'
RL_POLICY_PATH = 'rl_policy_net.pth'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def calculate_geometry_torch(coeffs_tensor, N_elements=32, pitch=0.38e-3):
    """
    Calculate probe geometry from polynomial coefficients.
    Copied from inspect_h5.ipynb
    """
    # Ensure inputs are tensor
    if not isinstance(coeffs_tensor, torch.Tensor):
        coeffs_tensor = torch.tensor(coeffs_tensor, dtype=torch.float32)
        
    if coeffs_tensor.dim() == 1:
        coeffs_tensor = coeffs_tensor.unsqueeze(0) # (1, 4)

    B = coeffs_tensor.shape[0]
    device = coeffs_tensor.device
    idx = torch.arange(N_elements, device=device)
    
    # Calculate xm based on element index and pitch
    xm_base = (idx - (N_elements - 1) / 2) * pitch
    
    # EXPAND and CAST to the same dtype as coeffs_tensor
    xm = xm_base.unsqueeze(0).expand(B, N_elements).to(dtype=coeffs_tensor.dtype)
    
    xm_poly = xm * 1e3
    # coefficients are typically c3*x^3 + c2*x^2 + c1*x + c0
    # X_matrix: (B, N, 4) -> [x^3, x^2, x^1, x^0]
    X_matrix = torch.stack([xm_poly**3, xm_poly**2, xm_poly, torch.ones_like(xm_poly)], dim=2)
    A_matrix = coeffs_tensor.unsqueeze(2) # (B, 4, 1)
    
    # Matrix multiplication: (B, N, 4) @ (B, 4, 1) -> (B, N, 1)
    zm = torch.matmul(X_matrix, A_matrix).squeeze(-1)
    return xm, zm * 1e-3

    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0) # (1, 2, 32, W)

def preprocess_rf(rf_data):
    """
    Preprocess RF data: Hilbert Transform -> Envelope & Phase -> STRICT RESIZE 32x2120 -> Stack -> Normalize
    Matches dataset.py logic.
    rf_data shape: (32, ~2000)
    """
    analytic_signal = hilbert(rf_data, axis=1)
    envelope = np.abs(analytic_signal)
    phase = np.angle(analytic_signal)
    
    # STRICT RESIZING to (32, 2120) as per user request
    target_size = (2120, 32)
    envelope = cv2.resize(envelope, target_size)
    phase = cv2.resize(phase, target_size)
    
    # Stack: (2, 32, 2120)
    input_np = np.stack([envelope, phase], axis=0)
    
    # NO MODEL INPUT NORMALIZATION
    
    return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0) # (1, 2, 32, 2120)

def load_models():
    print(f"Loading Base Model from {MODEL_PATH}...")
    base_model = FlexSANet2D_Poly_MultiScale().to(device)
    base_model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    base_model.eval()
    
    print(f"Loading RL Agent from {RL_POLICY_PATH}...")
    # Initialize agent with config params (read internally in DQNAgent)
    agent = DQNAgent(state_dim=rl_config.STATE_DIM, action_dim=rl_config.NUM_ACTIONS)
                     
    agent.policy_net.load_state_dict(torch.load(RL_POLICY_PATH, map_location=device))
    agent.policy_net.eval()
    
    return base_model, agent

def evaluate_file(file_path, base_model, agent, embedding_hook_container):
    filename = os.path.basename(file_path)
    print(f"\nProcessing {filename}...")
    
    try:
        with h5py.File(file_path, 'r') as f:
            gt_coeffs = torch.tensor(f['Probe']['poly_coeffs'][:].flatten(), dtype=torch.float32).to(device)
            rf_data = f['Data']['RF_raw_flex'][:]
            
        # Preprocess and Infer
        input_tensor = preprocess_rf(rf_data).to(device)
        
        with torch.no_grad():
            # Forward pass through base model to get initial coeffs and embedding
            pred_coeffs = base_model(input_tensor).squeeze(0) # (4,)
            embedding = embedding_hook_container['feat'].squeeze(0) # (1351,)
        
        # RL Loop uses RAW coefficients (because ACTION_STEPS are Raw-scaled)
        current_coeffs = pred_coeffs.clone() # Raw
        coeffs_history = [current_coeffs.clone()]
        actions_taken = []
        rewards = []
        mses = []
        
        # Calculate initial MSE (Raw)
        initial_mse = torch.mean((current_coeffs - gt_coeffs)**2).item()
        mses.append(initial_mse)
        
        print(f"  Step 0: Initial MSE (Raw): {initial_mse:.6f}")
        
        for step in range(1, rl_config.MAX_STEPS_PER_EPISODE + 1):
            # Construct State: [Raw Coeffs, Embedding]
            state_tensor = torch.cat([current_coeffs, embedding]).unsqueeze(0) 
            
            # Select Action
            with torch.no_grad():
                action_idx = agent.policy_net(state_tensor).argmax(dim=1).item()
                
            # Apply Action to RAW Coeffs
            prev_mse = torch.mean((current_coeffs - gt_coeffs)**2).item()
            
            if action_idx == rl_config.NO_CHANGE_ACTION:
                action_desc = "No Change"
            else:
                act_info = rl_config.ACTION_STEPS[action_idx]
                coeff_idx = act_info['index']
                change_val = act_info['change']
                current_coeffs[coeff_idx] += change_val
                action_desc = f"Coeff {coeff_idx} {'+' if change_val > 0 else ''}{change_val}"
            
            curr_mse = torch.mean((current_coeffs - gt_coeffs)**2).item()
            reward = (prev_mse - curr_mse) * 1000.0
            
            actions_taken.append(action_desc)
            rewards.append(reward)
            mses.append(curr_mse)
            coeffs_history.append(current_coeffs.clone())
            
            print(f"  Step {step}: Action: {action_desc} | Reward: {reward:.4f} | MSE: {curr_mse:.6f}")
            
        # Prepare for Plotting: 
        # Pass NORMALIZED GT (as requested)
        # Pass RAW Initial Prediction (as requested)
        # Pass RAW Refined Prediction (as requested)
        # plot_results will "denormalize" ALL of them.
        
        gt_coeffs_norm = normalize_coeffs(gt_coeffs)
        initial_coeffs_raw = coeffs_history[0]
        final_coeffs_raw = coeffs_history[-1]
            
        plot_results(filename, gt_coeffs_norm, initial_coeffs_raw, final_coeffs_raw)
        
    except Exception as e:
        print(f"Error evaluating {filename}: {e}")
        import traceback
        traceback.print_exc()

def denormalize_coeffs(norm_coeffs):
    """
    Reverse Min-Max normalization.
    val = val_norm * (max - min) + min
    """
    import rl_config
    if isinstance(norm_coeffs, torch.Tensor):
        norm_coeffs = norm_coeffs.detach().cpu().numpy()
        
    min_vals = np.array(rl_config.COEFF_MIN)
    max_vals = np.array(rl_config.COEFF_MAX)
    
    orig_coeffs = norm_coeffs * (max_vals - min_vals) + min_vals
    
    # Convert back to tensor if needed or return numpy?
    # Plotting expects Tensor for calculate_geometry_torch
    return torch.tensor(orig_coeffs, dtype=torch.float32)

def normalize_coeffs(coeffs):
    import rl_config
    min_vals = np.array(rl_config.COEFF_MIN)
    max_vals = np.array(rl_config.COEFF_MAX)
    
    if isinstance(coeffs, torch.Tensor):
        coeffs = coeffs.cpu().numpy()
        
    norm_coeffs = (coeffs - min_vals) / (max_vals - min_vals)
    return torch.tensor(norm_coeffs, dtype=torch.float32).to(device)

def plot_results(filename, gt_coeffs_input, initial_coeffs_input, final_coeffs_input):
    # STRICTLY FOLLOW USER REQUEST: Denormalize ALL three coefficients
    # 1. Denormalize GT (which was passed as Normalized)
    gt_coeffs_denorm = denormalize_coeffs(gt_coeffs_input).to(device)
    
    # 2. Denormalize Initial Pred (which was passed as RAW)
    # The user explicitly asked to "denormalize the coeffs predicted by rl and trained_model"
    # This implies treating the RAW output as if it needs expanding.
    initial_coeffs_denorm = denormalize_coeffs(initial_coeffs_input).to(device)
    
    # 3. Denormalize RL Refined (which is refined RAW)
    final_coeffs_denorm = denormalize_coeffs(final_coeffs_input).to(device)

    # Calculate Geometries using DENORMALIZED values
    xm, zm_gt = calculate_geometry_torch(gt_coeffs_denorm)
    _, zm_init = calculate_geometry_torch(initial_coeffs_denorm)
    _, zm_final = calculate_geometry_torch(final_coeffs_denorm)
    
    xm = xm.cpu().numpy().flatten() * 1000 # mm
    zm_gt = zm_gt.cpu().numpy().flatten() * 1000 # mm
    zm_init = zm_init.cpu().numpy().flatten() * 1000 # mm
    zm_final = zm_final.cpu().numpy().flatten() * 1000 # mm
    
    # Check coefficient values (Denormalized)
    print(f"\n[{filename}] Coefficient Comparison (Denormalized/Expanded):")
    print(f"  GT (Orig):       {gt_coeffs_denorm.cpu().numpy()}")
    print(f"  Initial (Exp):   {initial_coeffs_denorm.cpu().numpy()}")
    print(f"  Final (Exp):     {final_coeffs_denorm.cpu().numpy()}")
    
    # Plotting - sharey=False to handle scale discrepancies
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
    
    # GT Geometry
    axs[0].plot(xm, zm_gt, 'k-', linewidth=2, label='Ground Truth')
    axs[0].set_title('Original (GT)')
    axs[0].set_xlabel('Lateral Position (mm)')
    axs[0].set_ylabel('Axial Depth (mm)')
    axs[0].grid(True, alpha=0.3)
    axs[0].invert_yaxis()
    axs[0].legend()

    # Initial Prediction
    axs[1].plot(xm, zm_init, 'b--', linewidth=2, label='Initial Pred')
    axs[1].set_title('Model Predicted')
    axs[1].set_xlabel('Lateral Position (mm)')
    axs[1].grid(True, alpha=0.3)
    axs[1].invert_yaxis()
    axs[1].legend()

    # RL Refined
    axs[2].plot(xm, zm_final, 'r-', linewidth=2, label='RL Refined')
    axs[2].set_title('RL Predicted')
    axs[2].set_xlabel('Lateral Position (mm)')
    axs[2].grid(True, alpha=0.3)
    axs[2].invert_yaxis()
    axs[2].legend()
    
    plt.suptitle(f'Probe Geometry Refinement: {filename}')
    plt.tight_layout()
    
    out_path = os.path.join(RESULTS_DIR, filename.replace('.h5', '.png'))
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved comparison plot to {out_path}")

def main():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        
    # Setup Hook to get embedding from base model
    embeddings_container = {}
    def get_activation(name):
        def hook(model, input, output):
            # Capture input to head_poly
            embeddings_container['feat'] = input[0]
        return hook
        
    base_model, agent = load_models()
    base_model.head_poly.register_forward_hook(get_activation('head_poly'))
    
    # Get test files
    all_files = [f for f in os.listdir(EVAL_DATA_DIR) if f.endswith('.h5')]
    
    if not all_files:
        print(f"No H5 files found in {EVAL_DATA_DIR}")
        return
        
    selected_files = random.sample(all_files, min(2, len(all_files)))
    print(f"Selected {len(selected_files)} files for evaluation: {selected_files}")
    
    for fname in selected_files:
        fpath = os.path.join(EVAL_DATA_DIR, fname)
        evaluate_file(fpath, base_model, agent, embeddings_container)
        
    print(f"\nEvaluation complete. Results saved to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
