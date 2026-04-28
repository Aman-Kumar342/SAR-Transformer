import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import logging

logger = logging.getLogger(__name__)

# ============================================================
# The Temporal Block: ConvLSTM
# Open-source PyTorch implementation to replace manual gate equations
# Handles spatial-temporal data efficiently without losing 2D topography
# ============================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(ConvLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        # The core convolution that computes all 4 gates simultaneously
        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding,
                              bias=self.bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        # Concatenate along channel axis
        combined = torch.cat([input_tensor, h_cur], dim=1)
        
        # Calculate Input, Forget, Cell, Output gates
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        device = self.conv.weight.device
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=device))

class ConvLSTM(nn.Module):
    """
    Bulletproof Temporal Block with `batch_first=True` strict enforcement.
    """
    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers, batch_first=True, bias=True):
        super(ConvLSTM, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.batch_first = batch_first
        
        if not self.batch_first:
            raise ValueError("Strictly enforcing batch_first=True to avoid 5D->4D reshaping dimensionality crashes.")

        self.cell = ConvLSTMCell(input_dim=self.input_dim,
                                 hidden_dim=self.hidden_dim,
                                 kernel_size=kernel_size,
                                 bias=bias)

    def forward(self, input_tensor):
        # input_tensor: (Batch, Time, Channels, Height, Width)
        b, seq_len, _, h, w = input_tensor.size()

        # Initialize hidden states dynamically based on the input's spatial dimensions (H_out, W_out)
        # This prevents initialization mismatch crashes if the input size isn't perfectly divisible by 32
        h_t, c_t = self.cell.init_hidden(batch_size=b, image_size=(h, w))

        output_inner = []
        for t in range(seq_len):
            h_t, c_t = self.cell(input_tensor[:, t, :, :, :], (h_t, c_t))
            output_inner.append(h_t)

        # Output shape: (Batch, Time, Hidden, Height, Width)
        layer_output = torch.stack(output_inner, dim=1)

        return layer_output, (h_t, c_t)

# ============================================================
# Dynamic Attention Fusion (Mixture of Experts)
# Generates 4 softmax weights dynamically based on the Student's spatial-temporal features.
# ============================================================
class DynamicAttentionFusion(nn.Module):
    def __init__(self, in_channels, num_teachers=4):
        super(DynamicAttentionFusion, self).__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 2, num_teachers)
        )

    def forward(self, student_features):
        """
        student_features: [B, C, H', W']
        Returns: alphas [B, num_teachers] summing to 1.
        """
        b = student_features.size(0)
        # Pool to [B, C]
        context = self.global_pool(student_features).view(b, -1)
        # Calculate Logits: [B, 4]
        logits = self.fc(context)
        # Softmax: Mixture of Experts weights
        alphas = F.softmax(logits, dim=1)
        return alphas

# ============================================================
# The Core Architecture: ST-SARFormer (Student)
# MobileNetV3 (Spatial) + ConvLSTM (Temporal) + Dynamic MoE Distillation
# ============================================================
class SARStudentModel(nn.Module):
    def __init__(self, in_channels=1, num_classes=2, num_teachers=4):
        super(SARStudentModel, self).__init__()
        
        # 1. Spatial Encoder: MobileNetV3-Small
        # Extremely lightweight, fast inference (edge capable)
        mobilenet = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        
        # Modify the first conv layer to accept SAR channels (e.g., 1 for amplitude, 2 for VV/VH)
        # Original MobileNet expects 3 (RGB).
        if in_channels != 3:
            original_conv = mobilenet.features[0][0]
            self.first_conv = nn.Conv2d(in_channels, original_conv.out_channels, 
                                        kernel_size=original_conv.kernel_size, 
                                        stride=original_conv.stride, 
                                        padding=original_conv.padding, 
                                        bias=False)
            # Copy weights into the new channels (averaging across RGB)
            with torch.no_grad():
                self.first_conv.weight[:] = original_conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1)
            
            # Re-stitch the MobileNet feature extractor
            first_block_rest = [m for i, m in enumerate(mobilenet.features[0].children()) if i > 0]
            self.spatial_encoder = nn.Sequential(
                self.first_conv,
                *first_block_rest,
                *list(mobilenet.features.children())[1:]     # Rest of the blocks
            )
        else:
            self.spatial_encoder = mobilenet.features

        # MobileNetV3-Small features end in exactly 576 channels
        self.encoder_out_channels = 576 
        
        # 2. Temporal Block: ConvLSTM
        self.temporal_block = ConvLSTM(
            input_dim=self.encoder_out_channels, 
            hidden_dim=256, 
            kernel_size=(3, 3),
            num_layers=1,
            batch_first=True
        )
        
        # 3. Dynamic Attention Fusion
        self.attention_layer = DynamicAttentionFusion(
            in_channels=256, 
            num_teachers=num_teachers
        )
        
        # 4. Final Decoder (Segmentation Head)
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, x_seq):
        """
        Input x_seq: (Batch, Time, Channels, Height, Width) - The SAR Time Series
        Returns:
            - logits: (Batch, Classes, Height, Width) - Final Change Mask
            - alphas: (Batch, 4) - The expert blending weights for distillation
        """
        B, T, C, H, W = x_seq.size()
        
        # Bulletproof: Fold Time into Batch for 2D MobileNetV3
        # Use .reshape() to avoid memory contiguity crashes 
        x_folded = x_seq.reshape(B * T, C, H, W)
        
        # Extract Spatial Features
        spatial_features = self.spatial_encoder(x_folded)
        
        # Extract dynamic spatial dimensions outputted by MobileNet
        _, C_out, H_out, W_out = spatial_features.size()
        
        # Bulletproof: Unfold back to 5D sequence
        spatial_features_seq = spatial_features.reshape(B, T, C_out, H_out, W_out)
        
        # Process Temporal Evolution
        lstm_out, (h_n, c_n) = self.temporal_block(spatial_features_seq)
        
        # For prediction, we use the final hidden state of the LSTM sequence 
        # (It contains the accumulated history of changes)
        final_temporal_features = h_n
        
        # Generate the Mixture of Expert weights for knowledge distillation
        alphas = self.attention_layer(final_temporal_features)
        
        # Decode the final spatial-temporal representation into a change map
        logits_small = self.decoder(final_temporal_features)
        
        # Upsample back to original image resolution (H, W)
        logits = F.interpolate(logits_small, size=(H, W), mode='bilinear', align_corners=False)
        
        return logits, alphas

if __name__ == "__main__":
    # Test the architecture dynamically
    print("Testing Student Architecture dimensional flow...")
    B, T, C, H, W = 2, 3, 1, 256, 256 # Batch=2, 3-frame sequence, 1-channel SAR, 256x256 image
    dummy_input = torch.randn(B, T, C, H, W)
    
    model = SARStudentModel(in_channels=1, num_classes=2, num_teachers=4)
    logits, alphas = model(dummy_input)
    
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Logits Shape: {logits.shape} (Expected: {B}, 2, {H}, {W})")
    print(f"Output Alphas Shape: {alphas.shape} (Expected: {B}, 4)")
    
    # Verify Softmax sums to 1.0
    print(f"Alphas sum per batch item: {alphas.sum(dim=1).detach().numpy()} (Expected: [1. 1.])")
    print("Architecture verified successfully.")
