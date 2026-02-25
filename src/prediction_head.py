import torch
import torch.nn as nn

class MLMPredictionHead(nn.Module):
    def __init__(self, c_m):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(c_m, c_m),
            nn.GELU(),
            nn.Linear(c_m, 21)
        )
    
    def forward(self, m): return self.mlp(m)