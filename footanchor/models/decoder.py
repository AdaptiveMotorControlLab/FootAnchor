"""Current-frame pose decoding and MotionAdapter refinement."""

import torch
from torch import nn

from .motion_adapter import MotionAdapter
from .smpl_head import SMPLTransformerDecoderHead


class SpatialBlock(nn.Module):
    def __init__(self, hidden_dim=512, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.q_proj_self = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj_self = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj_self = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patches):
        batch_size, patch_count, hidden_dim = patches.shape
        q, k, v = [
            projection(patches).reshape(
                batch_size, patch_count, self.num_heads, hidden_dim // self.num_heads
            ).transpose(1, 2)
            for projection in (self.q_proj_self, self.k_proj_self, self.v_proj_self)
        ]
        weights = (q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)).softmax(dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape_as(patches)
        patches = self.ln1(patches + self.dropout(attended))
        return self.ln3(patches + self.dropout(self.ffn(patches)))


class MotionAdapterDecoder(nn.Module):
    def __init__(self, smpl_root, *, num_layers, state_dim, motion_heads):
        super().__init__()
        input_dim = 1280
        hidden_dim = 512
        self.layers = nn.ModuleList(SpatialBlock(hidden_dim) for _ in range(num_layers))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, input_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.smpl_head = SMPLTransformerDecoderHead(smpl_root, context_dim=input_dim)
        self.motion = MotionAdapter(input_dim, state_dim, motion_heads)

    def frame_predictions(self, patches):
        residual = self.input_proj(patches)
        for layer in self.layers:
            residual = layer(residual)
        context = patches + self.out_proj(residual)
        # The ViT-H 256 × 192 crop produces a 16 × 12 patch grid.
        context = context.transpose(1, 2).reshape(patches.shape[0], -1, 16, 12)
        return self.smpl_head(context)

    def step(self, patches, state):
        pose, shape, camera = self.frame_predictions(patches)
        pose, state = self.motion.step(patches, pose, state)
        return pose, shape, camera, state

    def training_sequence(self, patches):
        batch_size, length, patch_count, channels = patches.shape
        pose, shape, camera = self.frame_predictions(patches.reshape(-1, patch_count, channels))
        pose = pose.reshape(batch_size, length, -1)
        state = None
        refined = []
        for frame in range(length):
            refined_pose, state = self.motion.step(patches[:, frame], pose[:, frame], state)
            refined.append(refined_pose)
        return torch.stack(refined, dim=1), shape.reshape(batch_size, length, 10), camera.reshape(batch_size, length, 3)
