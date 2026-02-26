import numpy as np
import scipy.stats

def calculate_rewards(bmode, env=None):
    """
    Calculates 4 distinct reward metrics.
    Args:
        bmode: Log-compressed image (dB), used for visual sharpness (a2).
        env: Linear envelope image, used for physics metrics (a0, a1, a3). 
             If None, tries to un-log bmode (not recommended).
    Returns a dictionary: {'a3': val, 'a2': val, 'a1': val, 'a0': val}
    """
    # Use env if available for physics metrics
    img_linear = env if env is not None else np.power(10, bmode/20.0)
    
    # Calculate 4 mathematically distinct metrics (Round 5 - Universal Autocorr)
    # User Request: "all coeffs use autocorr width as the reward"
    width = get_autocorr_width_reward(img_linear)
    rewards = {}
    rewards['a0'] = width
    rewards['a1'] = width
    rewards['a2'] = width
    rewards['a3'] = width
    return rewards

# --- 4 Distinct Reward Functions (Round 4) ---

def get_intensity_reward(img):
    """
    Metric 1: Statistical Max (Intensity).
    Target: Maximize.
    Used for a0 (Offset).
    Math: Max pixel value.
    Logic: Constructive interference maximizes peak signal.
    """
    return np.max(img)

def get_lateral_asymmetry_reward(img):
    """
    Metric 2: Lateral Asymmetry.
    Target: Minimize.
    Used for a1 (Linear).
    Math: L1 difference between profile and flipped profile.
    """
    lateral_profile = np.sum(img, axis=0)
    if np.sum(lateral_profile) > 1e-9:
        diff = np.abs(lateral_profile - np.flip(lateral_profile))
        return np.sum(diff)
    return 1000.0

def get_speckle_contrast_reward(img):
    """
    Metric 3: Global Speckle Contrast.
    Target: Maximize.
    Used for a2 (Quad).
    Math: Standard Deviation / Mean.
    Logic: A focused point target has high variance (bright spot, dark background) and low mean.
           Defocusing smears energy, lowering variance relative to mean.
    """
    mu = np.mean(img)
    if mu > 1e-12:
        sigma = np.std(img)
        return sigma / mu
    return 0.0


# a3 remains Autocorr Width (Minimize)
def get_autocorr_width_reward(img):
    """
    Metric 4: Signal Correlation Width (Resolution).
    Target: Minimize.
    Used for a3 (Cubic) to punish side lobes/asymmetry.
    Math: Width of the lateral autocorrelation function.
    """
    lateral_profile = np.sum(img, axis=0)
    if np.sum(lateral_profile) > 1e-9:
        prof = lateral_profile - np.mean(lateral_profile)
        acorr = np.correlate(prof, prof, mode='full')
        acorr = acorr[acorr.size // 2:]
        # Normalize
        acorr_norm = acorr / (acorr[0] + 1e-12)
        # Sum of absolute normalized autocorrelation = Width estimate
        return np.sum(np.abs(acorr_norm))
    return 1000.0
