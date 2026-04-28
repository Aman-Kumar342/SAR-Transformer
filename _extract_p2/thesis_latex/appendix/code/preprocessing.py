import torch
import torch.nn as nn
from sklearn.preprocessing import PowerTransformer
import numpy as np

class SARGPUPreprocessor(nn.Module):
    """
    Bulletproof PyTorch port of Scikit-Learn's Yeo-Johnson PowerTransformer.
    This module eliminates CPU bottleneck in DataLoader __getitem__ by moving the 
    transformation dynamically to the GPU.
    """
    def __init__(self, param_path='sar_norm_params.pt'):
        super().__init__()
        try:
            params = torch.load(param_path, weights_only=True)
        except FileNotFoundError:
            # Fallback for default initialization if offline fit hasn't run yet
            params = {
                'lambdas': torch.tensor([1.0]),
                'means': torch.tensor([0.0]),
                'stds': torch.tensor([1.0])
            }
        
        # Register as buffers so they move to the GPU automatically with the model
        # Reshape to (1, C, 1, 1) for easy broadcasting over batched images (B, C, H, W)
        self.register_buffer('lambdas', params['lambdas'].view(1, -1, 1, 1))
        self.register_buffer('means', params['means'].view(1, -1, 1, 1))
        self.register_buffer('stds', params['stds'].view(1, -1, 1, 1))
        
    def forward(self, x):
        """
        x: Raw SAR batch on the GPU, shape (B, C, H, W)
        """
        # 1. Apply log1p (Vectorized on GPU). Converts multiplicative speckle to additive.
        x_log = torch.log1p(x)
        
        # 2. Apply Yeo-Johnson (Positive branch only, since log1p(x) >= 0)
        # Formula: ((x + 1)**lambda - 1) / lambda  (fallback to log(x+1) if lambda==0)
        
        # Create a mask for safely handling lambda == 0
        lambda_is_zero = (self.lambdas == 0)
        
        # Calculate YJ safely
        safe_lambdas = torch.where(lambda_is_zero, torch.ones_like(self.lambdas), self.lambdas)
        yj_x = torch.where(
            lambda_is_zero,
            torch.log(x_log + 1.0),
            (torch.pow(x_log + 1.0, self.lambdas) - 1.0) / safe_lambdas
        )
        
        # 3. Standardize (Z-score normalization)
        out = (yj_x - self.means) / self.stds
        
        return out


def fit_yeo_johnson_offline(subset_data_path, out_param_path='sar_norm_params.pt'):
    """
    Fits the Scikit-Learn PowerTransformer on a subset of the data offline
    to avoid Out-of-Memory (OOM) errors. Extracts the parameters for the GPU module.
    
    Args:
        subset_data_path: Path to a numpy array of shape (N_pixels, C_channels)
                          containing a random sample of raw SAR pixels.
    """
    print(f"Loading raw SAR pixel subset from {subset_data_path}...")
    try:
        raw_pixels = np.load(subset_data_path)
    except FileNotFoundError:
        print("Subset file not found. Create a random subset of your SAR imagery first.")
        return
        
    # Must apply log1p *before* fitting Yeo-Johnson to match the PyTorch pipeline
    log_pixels = np.log1p(raw_pixels)
    
    print("Fitting Yeo-Johnson PowerTransformer (MLE)...")
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    pt.fit(log_pixels)
    
    # Extract the learned parameters
    lambdas = torch.tensor(pt.lambdas_, dtype=torch.float32)
    means = torch.tensor(pt._scaler.mean_, dtype=torch.float32)
    stds = torch.tensor(pt._scaler.scale_, dtype=torch.float32)
    
    print(f"Optimal Lambdas per channel: {lambdas.numpy()}")
    print(f"Means: {means.numpy()}, Stds: {stds.numpy()}")
    
    # Save the lightweight tensors to a PyTorch file
    torch.save({
        'lambdas': lambdas,
        'means': means,
        'stds': stds
    }, out_param_path)
    
    print(f"Saved Yeo-Johnson parameters to {out_param_path} for GPU inference.")

if __name__ == "__main__":
    # If run directly, generate dummy parameters to allow testing the training loop
    print("Generating fallback parameters for initial testing...")
    dummy_lambdas = torch.tensor([0.5, 0.5]) # Assuming Dual-Pol SAR (VV, VH)
    dummy_means = torch.tensor([0.0, 0.0])
    dummy_stds = torch.tensor([1.0, 1.0])
    
    torch.save({
        'lambdas': dummy_lambdas,
        'means': dummy_means,
        'stds': dummy_stds
    }, 'sar_norm_params.pt')
    print("Dummy params saved to 'sar_norm_params.pt'")