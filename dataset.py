
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from trained_model import FlexSANet2D_Poly_MultiScale
import rl_config

class RLDataset(Dataset):
    def __init__(self, data_dir, model_path=None, cache_file='rl_cache_img.pt'):
        self.data_dir = data_dir
        self.cache_file = cache_file
        self.items = [] # List of dicts
        
        if os.path.exists(cache_file):
            print(f"Loading cached dataset from {cache_file}...")
            self.items = torch.load(cache_file)
        elif model_path:
            print("Cache not found. Generating dataset using base model...")
            self._generate_cache(model_path)
        else:
            raise ValueError("No cache found and no model_path provided to generate it.")
            
    def _generate_cache(self, model_path):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        model = FlexSANet2D_Poly_MultiScale().to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=False) 
        model.eval()
        
        h5_files = [f for f in os.listdir(self.data_dir) if f.endswith('.h5')]
        
        for idx, fname in enumerate(h5_files):
            if idx % 50 == 0:
                print(f"Processing {idx}/{len(h5_files)}: {fname}")
            
            fpath = os.path.join(self.data_dir, fname)
            try:
                with h5py.File(fpath, 'r') as f:
                    
                    # 1. Ground Truth Coeffs
                    gt_coeffs = f['Probe']['poly_coeffs'][:].flatten()
                    
                    # 2. Raw RF Data
                    raw_data = f['Data']['RF_raw_flex'][:]
                    # Ensure shape (Nt, 32) -> if (32, Nt) transposing to (Nt, 32)
                    # NOTE: Our beamformer expects (1, 32, Nt). 
                    # Let's store as (32, Nt) or (Nt, 32) and fix in env?
                    # Consistently store as standard: (Nt, 32) seems to be the common raw format on disk
                    if raw_data.shape[0] == 32:
                        raw_data = raw_data.T
                        
                    # 3. Parameters
                    # Use logic from verified notebook
                    if 'Simulation' in f:
                        fs_val = f['Simulation']['fs'][()] if 'fs' in f['Simulation'] else 40e6
                        fc_val = f['Simulation']['fc'][()] if 'fc' in f['Simulation'] else 5e6
                    else:
                        fs_val = 40e6
                        fc_val = 5e6
                        
                    if isinstance(fs_val, np.ndarray): fs_val = fs_val.item()
                    if isinstance(fc_val, np.ndarray): fc_val = fc_val.item()
                    
                    fs = fs_val if fs_val > 1e5 else fs_val * 1e6
                    fc = fc_val if fc_val > 1e5 else fc_val * 1e6
                    
                    # 4. Get Initial Prediction
                    # Preprocess for model input
                    input_tensor = self.preprocess_for_model(raw_data).to(device)
                    with torch.no_grad():
                        pred_coeffs = model(input_tensor)
                        
                    self.items.append({
                        'gt_coeffs': torch.tensor(gt_coeffs, dtype=torch.float32),
                        'pred_coeffs': pred_coeffs.cpu().squeeze(0), # Raw predicted
                        'rf_data': torch.tensor(raw_data, dtype=torch.float32), # (Nt, 32)
                        'fs': float(fs),
                        'fc': float(fc)
                    })
                    
            except Exception as e:
                print(f"Error processing {fname}: {e}")
                import traceback
                traceback.print_exc()
                
        torch.save(self.items, self.cache_file)
        print(f"Saved dataset with {len(self.items)} samples to {self.cache_file}")

    def preprocess_for_model(self, rf_data):
        # Specific preprocessing for the coeff prediction model
        # rf_data: (Nt, 32)
        # Needs: (1, 2, 32, 2120)
        from scipy.signal import hilbert
        import cv2
        
        if rf_data.shape[0] != 32:
            rf_t = rf_data.T # (32, Nt)
        else:
            rf_t = rf_data
        analytic_signal = hilbert(rf_t, axis=1)
        envelope = np.abs(analytic_signal)
        phase = np.angle(analytic_signal)
        
        target_size = (2120, 32) # w, h
        envelope = cv2.resize(envelope, target_size)
        phase = cv2.resize(phase, target_size)
        
        input_np = np.stack([envelope, phase], axis=0) # (2, 32, 2120)
        return torch.tensor(input_np, dtype=torch.float32).unsqueeze(0)

    def normalize_coeffs(self, coeffs):
        """
        Min-Max normalization to [0, 1] range.
        val_norm = (val - min) / (max - min)
        """
        min_vals = np.array(rl_config.COEFF_MIN)
        max_vals = np.array(rl_config.COEFF_MAX)
        
        if isinstance(coeffs, torch.Tensor):
            coeffs = coeffs.cpu().numpy()
            
        norm_coeffs = (coeffs - min_vals) / (max_vals - min_vals)
        return torch.tensor(norm_coeffs, dtype=torch.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        
        # Return Normalized GT for Reward Calculation (if doing MSE on coeffs)
        # User requested: "compute the mse loss betweeen cooefs instead of geomtries"
        # So we should provide Normalized GT coeffs, and the agent will update Normalized Pred coeffs.
        
        norm_gt = self.normalize_coeffs(item['gt_coeffs'])
        raw_pred = item['pred_coeffs']
        
        return {
            'gt_coeffs_norm': norm_gt,
            'pred_coeffs_raw': raw_pred, # Raw, needs to be normalized before starting? Or environment handles it?
            # Actually, RL Env usually starts with CURRENT state. 
            # If state is Image, we generate image from Raw Preds.
            # But the 'coefficients' we are refining... are they normalized or raw space?
            # Config actions (0.002, etc.) look like normalized space steps or small raw steps?
            # Previously: "dataset.py should normalize only Ground Truth (GT) coefficients and return predicted coefficients in their raw scale."
            # "RL loop operates on raw current_coeffs"
            # SO: We return raw params.
            
            'rf_data': item['rf_data'],
            'fs': item['fs'],
            'fc': item['fc']
        }
