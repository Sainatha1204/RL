import os
import sys
import h5py
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg') # Non-interactive backend to prevent TclError
import matplotlib.pyplot as plt
# Set CUDA_PATH programmatically for CuPy if needed
os.environ['CUDA_PATH'] = r"C:\anaconda3\envs\usbeam"
bin_path = r"C:\anaconda3\envs\usbeam\bin"
os.environ['PATH'] = bin_path + ";" + os.environ['PATH']
try:
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(bin_path)
except Exception:
    pass

from beamforming_utils import run_das_beamformer, calculate_geometry
from rewards import calculate_rewards

# Configuration
DATA_DIR = r"C:\Users\researcher\Desktop\rl_miccai\evaluation_data"
FILENAME = "cyst_0001.h5"
# Use absolute path for output to avoid CWD confusion
OUTPUT_DIR = r"C:\Users\researcher\Desktop\rl_miccai\coeff_analysis" 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Coefficients Names and Initials (Approximate logic, will read from file)
COEFF_NAMES = ['a3 (Cubic)', 'a2 (Quad)', 'a1 (Linear)', 'a0 (Offset)']
STEP_SIZES = [0.0005, 0.0005, 0.0005, 0.0005] # Uniform step size for now, can adjust
# Specific step sizes based on distribution StdDev (approx std/2 or similar)
# Index 0 (Cubic): Std 0.0046 -> User Step 0.0005
# Index 1 (Quad): Std 0.0122 -> User Step 0.001
# Index 2 (Linear): Std 0.1653 -> User Step 0.015
# Index 3 (Offset): Std 0.4292 -> User Step 0.04
STEP_SIZES_MAP = {
    0: 0.0005, # Cubic
    1: 0.001,  # Quad
    2: 0.015,  # Linear
    3: 0.04    # Offset
}

# Helper lambda for formatting
fmt = lambda m: ", ".join([f"{k}: {v:.4f}" for k, v in m.items()])

def main():
    file_path = os.path.join(DATA_DIR, FILENAME)
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Loading {FILENAME}...")
    with h5py.File(file_path, 'r') as f:
        gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
        rf_data = f['Data']['RF_raw_flex'][:]
        fs = 40e6; fc = 5e6 # simplified defaults from previous script logic
        if 'Simulation' in f:
             if 'fs' in f['Simulation']: fs = f['Simulation']['fs'][()] 
             if 'fc' in f['Simulation']: fc = f['Simulation']['fc'][()]
        
        # Ensure scalar
        if hasattr(fs, 'item'): fs = fs.item()
        if hasattr(fc, 'item'): fc = fc.item()
        if fs < 1e5: fs *= 1e6
        if fc < 1e5: fc *= 1e6

    # 1. Baseline (GT)
    gt_coeffs_t = torch.tensor(gt_coeffs, dtype=torch.float32).to(DEVICE)
    xm_gt, zm_gt = calculate_geometry(gt_coeffs_t, device=DEVICE)
    # Disable Z-norm to allow a0 optimization
    env_gt, bmode_gt = run_das_beamformer(rf_data, xm_gt[0], zm_gt[0], fs, fc, normalize_z=False)
    rewards_gt = calculate_rewards(bmode_gt, env=env_gt)
    print(f"GT Rewards: {rewards_gt}")

    # 2. Iterate over each coefficient
    METRIC_KEYS = ['a3', 'a2', 'a1', 'a0']
    METRIC_DESCS = [
        'Lateral Resolution (Autocorr Width)', 
        'Lateral Resolution (Autocorr Width)', 
        'Lateral Resolution (Autocorr Width)', 
        'Lateral Resolution (Autocorr Width)'
    ]
    # Target direction: 'min' or 'max'
    # All Min Width
    METRIC_TARGETS = ['min', 'min', 'min', 'min']

    for idx in range(4): # 0=a3, 1=a2, 2=a1, 3=a0
        coeff_name = COEFF_NAMES[idx]
        metric_key = METRIC_KEYS[idx]
        metric_desc = METRIC_DESCS[idx]
        target_dir = METRIC_TARGETS[idx]
        
        dir_name = f"analysis_a{3-idx}_autocorr" # Distinct output
        full_out_dir = os.path.join(OUTPUT_DIR, dir_name)
        if not os.path.exists(full_out_dir):
            os.makedirs(full_out_dir)
            
        print(f"\nAnalyzing {coeff_name} (Index {idx})...")
        report_path = os.path.join(full_out_dir, "report.txt")
        gt_metric_val = rewards_gt[metric_key]
        
        report_lines = [
            f"Analysis for {coeff_name}", 
            f"Baseline Coeffs: {gt_coeffs}", 
            f"Target Metric: {metric_desc}",
            f"Goal: {target_dir.upper()}IMIZE",
            f"GT Metric Value: {gt_metric_val:.4f}",
            "-"*60
        ]
        
        # Determine delta for this coefficient
        delta = STEP_SIZES_MAP[idx]
        
        # Steps to take: 2 increments, 2 decrements
        steps = [
            ("Inc_2", 2*delta),
            ("Inc_1", delta),
            ("Dec_1", -delta),
            ("Dec_2", -2*delta)
        ]
        
        for step_name, d_val in steps:
            # Modify Coeffs
            curr_coeffs = gt_coeffs.copy()
            curr_coeffs[idx] += d_val
            
            # Beamform
            c_t = torch.tensor(curr_coeffs, dtype=torch.float32).to(DEVICE)
            xm, zm = calculate_geometry(c_t, device=DEVICE)
            env, bmode = run_das_beamformer(rf_data, xm[0], zm[0], fs, fc, normalize_z=False)
            
            # Calculate Rewards
            metrics = calculate_rewards(bmode, env=env)
            new_metric_val = metrics[metric_key]
            
            # Log
            delta_metric = new_metric_val - gt_metric_val
            
            # Judgment: Good if perturbed value is WORSE than GT
            # If Target=MAX, Good if new < GT (delta < 0)
            # If Target=MIN, Good if new > GT (delta > 0)
            is_good = False
            if target_dir == 'max':
                if new_metric_val < gt_metric_val: is_good = True
            else: # min
                if new_metric_val > gt_metric_val: is_good = True
            
            status_str = "GOOD (GT is optimal)" if is_good else "BAD (Deviation improved metric)"
            
            line = (f"Step: {step_name} (Delta {d_val:.1e})\n"
                    f"  Modified Coeffs: {curr_coeffs}\n"
                    f"  {metric_desc}: {gt_metric_val:.4f} -> {new_metric_val:.4f} (Delta: {delta_metric:+.4f})\n"
                    f"  Status: {status_str}")
            report_lines.append(line)
            report_lines.append("-" * 20)
            
            # Diff for plotting
            diff = bmode_gt - bmode
            max_abs_diff = np.max(np.abs(diff))
            
            # Plot Composite
            fig, axs = plt.subplots(2, 2, figsize=(14, 10))
            
            # Correct Extent: Width 15mm (-7.5 to 7.5), Depth 50mm (0 to 50)
            extent_val = [-7.5, 7.5, 50, 0]
            
            # GT
            axs[0,0].imshow(bmode_gt.T, aspect='auto', cmap='gray', extent=extent_val)
            axs[0,0].set_title(f"GT (a{3-idx}={gt_coeffs[idx]:.5f})\n{metric_key}: {gt_metric_val:.4f}")
            axs[0,0].axis('off')
            
            # New
            axs[0,1].imshow(bmode.T, aspect='auto', cmap='gray', extent=extent_val)
            axs[0,1].set_title(f"Modified (Delta {d_val:.1e})\n{metric_key}: {new_metric_val:.4f}\n{status_str}")
            axs[0,1].axis('off')

            # Diff Composite
            im_d = axs[1,0].imshow(diff.T, aspect='auto', cmap='bwr', extent=extent_val, vmin=-max_abs_diff, vmax=max_abs_diff)
            axs[1,0].set_title(f"Difference (GT - Mod)\nMax Diff: {max_abs_diff:.6f}")
            axs[1,0].axis('off')
            fig.colorbar(im_d, ax=axs[1,0])
            
            # Geometry
            # Convert to mm (Handle Tensor or Numpy)
            def to_np(v):
                if isinstance(v, torch.Tensor):
                    return v.detach().cpu().numpy()
                return v
            
            x_gt_mm = to_np(xm_gt[0]) * 1000
            z_gt_mm = to_np(zm_gt[0]) * 1000
            x_mod_mm = to_np(xm[0]) * 1000
            z_mod_mm = to_np(zm[0]) * 1000
            
            # Plot Probes
            axs[1,1].plot(x_gt_mm, z_gt_mm, 'ko-', label='GT', markersize=4, linewidth=2)
            axs[1,1].plot(x_mod_mm, z_mod_mm, 'rx--', label='Mod', markersize=4, linewidth=2)
            axs[1,1].legend()
            axs[1,1].set_title(f"Probe Geometry (mm)\nStep: {step_name}")
            
            # User requested: No invert_yaxis, ylim from -0.5 to max y + 0.2
            max_y = max(np.max(z_gt_mm), np.max(z_mod_mm))
            axs[1,1].set_ylim(-0.5, max_y + 0.2) 
            # axs[1,1].set_aspect('equal') # REMOVED to match shape of other subplots (fill box)
            
            # Use explicit savefig on the figure object
            fig.tight_layout()
            fig.savefig(os.path.join(full_out_dir, f"plot_{step_name}.png"))
            plt.close(fig)

            # EXTRA IMAGE: Standalone Difference for 'Dec_1' as requested
            if step_name == "Dec_1":
                fig_diff, ax_diff = plt.subplots(figsize=(6, 8))
                im_diff = ax_diff.imshow(diff.T, aspect='auto', cmap='bwr', extent=extent_val, vmin=-max_abs_diff, vmax=max_abs_diff)
                ax_diff.set_title(f"Diff Only: {step_name}\nMax Diff: {max_abs_diff:.6f}")
                ax_diff.axis('off')
                fig_diff.colorbar(im_diff, ax=ax_diff)
                fig_diff.tight_layout()
                fig_diff.savefig(os.path.join(full_out_dir, f"diff_only_{step_name}.png"))
                plt.close(fig_diff)
            

            
        with open(report_path, 'w') as f:
            f.write("\n".join(report_lines))
        print(f"Saved analysis to {full_out_dir}")

if __name__ == "__main__":
    main()
