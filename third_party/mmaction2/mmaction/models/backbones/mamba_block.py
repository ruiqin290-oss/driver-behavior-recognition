import torch
import torch.nn as nn
from mamba_ssm.modules.mamba_simple import Mamba


class BiMambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.forward_mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.backward_mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.fuse = nn.Linear(dim * 2, dim)

    def forward(self, x):
        B, C, T, V = x.shape
        x_seq = x.permute(0, 3, 2, 1).contiguous().view(B * V, T, C)

        x_fwd = self.forward_mamba(x_seq)

        x_rev = torch.flip(x_seq, dims=[1])
        x_bwd = self.backward_mamba(x_rev)
        x_bwd = torch.flip(x_bwd, dims=[1])

        x_cat = torch.cat([x_fwd, x_bwd], dim=-1)
        x_out = self.fuse(x_cat)

        x_out = x_out.view(B, V, T, C).permute(0, 3, 2, 1).contiguous()
        return x_out


class HierarchicalMambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.short_term = BiMambaBlock(dim)
        self.long_term = BiMambaBlock(dim)

        self.spatial_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.temporal_proj = nn.Conv2d(dim, dim, kernel_size=1)

        self.fuse_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 2, kernel_size=1),
            nn.Sigmoid()
        )

        self.feedback_gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Sigmoid()
        )

        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x, return_feedback=False):
        # x: (B, C, T, V)
        spatial_feat = x

        short_feat = self.short_term(x)

        long_feat = short_feat[:, :, ::2, :]
        long_feat = self.long_term(long_feat)
        long_feat = long_feat.repeat_interleave(2, dim=2)
        long_feat = long_feat[:, :, :short_feat.size(2), :]

        temporal_feat = short_feat + long_feat

        spatial_feat = self.spatial_proj(spatial_feat)
        temporal_feat = self.temporal_proj(temporal_feat)

        fusion_in = torch.cat([spatial_feat, temporal_feat], dim=1)
        gates = self.fuse_gate(fusion_in)

        alpha = gates[:, 0:1, :, :]
        beta = gates[:, 1:2, :, :]

        out = alpha * spatial_feat + beta * temporal_feat
        out = self.norm(out)

        feedback = self.feedback_gate(temporal_feat)

        if return_feedback:
            return out, feedback
        return out