
import os
import sys
import h5py
import torch
import numpy as np
import matplotlib.pyplot as plt

# Set CUDA_PATH programmatically for CuPy if needed
os.environ['CUDA_PATH'] = r"C:\anaconda3\envs\usbeam"
os.environ['PATH'] = r"C:\anaconda3\envs\usbeam\bin;" + os.environ['PATH']

try:
    from beamforming_utils import run_das_beamformer, calculate_geometry
    print("Successfully imported beamforming_utils")
except ImportError as e:
    print(f"Error importing beamforming_utils: {e}")
    sys.exit(1)

def calculate_sharpness(img_bmode):
    """
    Calculate Spatial Frequency Energy (Sharpness) using 2D FFT.
    """
    # FFT
    f = np.fft.fft2(img_bmode)
    fshift = np.fft.fftshift(f)
    
    rows, cols = img_bmode.shape
    crow, ccol = rows // 2, cols // 2
    
    # High-pass filter (mask low frequencies)
    radius = 20
    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    fshift[mask_area] = 0
    
    # Magnitude
    magnitude = np.abs(fshift)
    metric = np.sum(magnitude)
    return metric

def main():
    # Configuration
    data_dir = r"C:\Users\researcher\Desktop\rl_miccai\evaluation_data"
    filename = "cyst_0001.h5"
    file_path = os.path.join(data_dir, filename)
    output_dir = "coeff_analysis" # Assuming script is run from project root, or absolute path
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Coeff Limits (Index 0 = Cubic, 1=Quad, 2=Lin, 3=Offset as per user info)
    COEFF_MIN = np.array([-0.009956801389917986, -0.06742312763283612, -0.3786071098004833, 0.6689206720122054])
    COEFF_MAX = np.array([0.009980172989172881, -0.01273221419905153, 0.3670149825605184, 2.4858517189231795])
    
    STEP_SIZE = 0.0005
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Processing {filename}...")
    
    with h5py.File(file_path, 'r') as f:
        gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
        rf_data = f['Data']['RF_raw_flex'][:]
        
        if 'Simulation' in f:
            fs = f['Simulation']['fs'][()] if 'fs' in f['Simulation'] else 40e6
            fc = f['Simulation']['fc'][()] if 'fc' in f['Simulation'] else 5e6
        else:
            fs = 40e6; fc = 5e6
        if isinstance(fs, np.ndarray): fs = fs.item()
        if isinstance(fc, np.ndarray): fc = fc.item()
        if fs < 1e5: fs *= 1e6
        if fc < 1e5: fc *= 1e6

    # Output Subfolder
    output_subdir = os.path.join(output_dir, "cubic_sharpness") 
    if not os.path.exists(output_subdir):
        os.makedirs(output_subdir)

    # 1. GT Image
    gt_coeffs_t = torch.tensor(gt_coeffs, dtype=torch.float32).to(device)
    xm_gt, zm_gt = calculate_geometry(gt_coeffs_t, device=device)
    print("Beamforming GT...")
    env_gt, bmode_gt = run_das_beamformer(rf_data, xm_gt[0], zm_gt[0], fs, fc, grid_size=(500, 500))
    metric_gt = calculate_sharpness(bmode_gt)
    
    # Format GT coeffs for title
    gt_str = np.array2string(gt_coeffs, precision=5, separator=',', suppress_small=True)

    # Report List
    report_lines = []
    report_lines.append(f"Cubic Coefficient Analysis Report")
    report_lines.append(f"File: {filename}")
    report_lines.append(f"GT Coeffs: {gt_str}")
    report_lines.append(f"GT Spatial Freq Energy: {metric_gt:.4f}")
    report_lines.append("-" * 50)

    # 2. Loop Modifications
    # Steps: +1, +2, -1, -2
    modifications = [
        ("Increment_1", STEP_SIZE),
        ("Increment_2", 2 * STEP_SIZE),
        ("Decrement_1", -STEP_SIZE),
        ("Decrement_2", -2 * STEP_SIZE)
    ]
    
    for name, delta in modifications:
        print(f"\n--- Processing {name} (Delta: {delta}) ---")
        
        # Modify Cubic Coeff (Index 0)
        new_coeffs = gt_coeffs.copy()
        new_coeffs[0] += delta
        
        # Clip Cubic Coeff
        new_coeffs[0] = np.clip(new_coeffs[0], COEFF_MIN[0], COEFF_MAX[0])
        val_str = f"{new_coeffs[0]:.6f}"
        print(f"New Cubic Coeff: {val_str}")
        
        # Beamform New
        new_coeffs_t = torch.tensor(new_coeffs, dtype=torch.float32).to(device)
        xm_new, zm_new = calculate_geometry(new_coeffs_t, device=device)
        env_new, bmode_new = run_das_beamformer(rf_data, xm_new[0], zm_new[0], fs, fc, grid_size=(500, 500))
        metric_new = calculate_sharpness(bmode_new)
        
        # Format New coeffs for title
        new_coeffs_str = np.array2string(new_coeffs, precision=5, separator=',', suppress_small=True)

        # Log to report
        report_lines.append(f"Step: {name}")
        report_lines.append(f"  Delta: {delta}")
        report_lines.append(f"  New Cubic Coeff: {val_str}")
        report_lines.append(f"  All Coeffs: {new_coeffs_str}")
        report_lines.append(f"  Spatial Freq Energy: {metric_new:.4f}")
        report_lines.append("-" * 30)

        # Plot
        fig, axs = plt.subplots(2, 2, figsize=(16, 12)) # Increase size for titles
        plt.subplots_adjust(hspace=0.4, wspace=0.3)
        
        # 1. GT Image
        axs[0, 0].imshow(bmode_gt.T, aspect='auto', cmap='gray', extent=[-10, 10, 50, 0]) # approx extent
        axs[0, 0].set_title(f"GT Image\nCoeffs: {gt_str}\nSpatial Freq Energy: {metric_gt:.2f}", fontsize=9)
        axs[0, 0].axis('off')
        
        # 2. New Image
        axs[0, 1].imshow(bmode_new.T, aspect='auto', cmap='gray', extent=[-10, 10, 50, 0])
        axs[0, 1].set_title(f"New Image (Cubic $\Delta$: {delta})\nCoeffs: {new_coeffs_str}\nSpatial Freq Energy: {metric_new:.2f}", fontsize=9)
        axs[0, 1].axis('off')
        
        # 3. Difference
        diff = bmode_gt - bmode_new
        im_diff = axs[1, 0].imshow(diff.T, aspect='auto', cmap='bwr', extent=[-10, 10, 50, 0])
        axs[1, 0].set_title("Difference (GT - New)")
        axs[1, 0].axis('off')
        plt.colorbar(im_diff, ax=axs[1, 0], fraction=0.046, pad=0.04)
        
        # 4. Geometry
        xm_mm_gt = xm_gt[0] * 1000
        zm_mm_gt = zm_gt[0] * 1000
        xm_mm_new = xm_new[0] * 1000
        zm_mm_new = zm_new[0] * 1000
        
        axs[1, 1].plot(xm_mm_gt, zm_mm_gt, 'k-o', label='GT', markersize=3, alpha=0.6)
        axs[1, 1].plot(xm_mm_new, zm_mm_new, 'r-x', label='New', markersize=3, alpha=0.6)
        axs[1, 1].set_title("Probe Geometry")
        axs[1, 1].set_xlabel("Lateral (mm)")
        axs[1, 1].set_ylabel("Axial (mm)")
        axs[1, 1].legend()
        axs[1, 1].grid(True)
        # NO INVERT Y-AXIS as per user request
        
        out_name = f"analysis_cubic_{name}.png"
        out_path = os.path.join(output_subdir, out_name)
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved {out_path}")

    # Write Report
    report_path = os.path.join(output_subdir, "report.txt")
    with open(report_path, 'w') as f:
        f.write("\n".join(report_lines))
    print(f"Saved report to {report_path}")

if __name__ == "__main__":
    main()
