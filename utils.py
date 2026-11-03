import comfy
import latent_preview
import node_helpers
import torch
import torch.nn.functional as F
import math


def normalize_mask_3d(mask):
    out = mask.clone()
    if out.dim() == 2:
        out = out.unsqueeze(0)
    elif out.dim() == 4:
        out = out.squeeze(-1) if out.shape[-1] == 1 else out.squeeze(1)
        
    return out.float().clamp(0, 1)
    
    
def match_batch_size(a, b):
    if a.shape[0] == b.shape[0]:
        return a, b
    
    n = max(a.shape[0], b.shape[0])    
    out_a = a.repeat(math.ceil(n / a.shape[0]), *([1] * (a.dim() - 1)))[:n]
    out_b = b.repeat(math.ceil(n / b.shape[0]), *([1] * (b.dim() - 1)))[:n]
    
    return out_a, out_b