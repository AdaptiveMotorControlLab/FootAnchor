"""Current-frame SMPL head adapted from HMR2."""

import einops
import numpy as np
import torch
from torch import nn

from .components.pose_transformer import TransformerDecoder


class SMPLTransformerDecoderHead(nn.Module):
    """HMR2 head predicting pose, shape and camera from current-frame ViT-H patches."""

    def __init__(self, smpl_root, context_dim=1280):
        super().__init__()
        transformer_args = dict(
            depth=6,
            heads=8,
            mlp_dim=1024,
            dim_head=64,
            dropout=0.0,
            context_dim=context_dim,
            num_tokens=1,
            token_dim=1,
            dim=1024,
        )
        self.transformer = TransformerDecoder(**transformer_args)

        dim = 1024
        npose = 24 * 6
        self.decpose = nn.Linear(dim, npose)
        self.decshape = nn.Linear(dim, 10)
        self.deccam = nn.Linear(dim, 3)
        nn.init.xavier_uniform_(self.decpose.weight, gain=0.01)
        nn.init.xavier_uniform_(self.decshape.weight, gain=0.01)
        nn.init.xavier_uniform_(self.deccam.weight, gain=0.01)

        with np.load(smpl_root / 'smpl_mean_params.npz') as mean_params:
            init_body_pose = torch.tensor(mean_params['pose'], dtype=torch.float32).unsqueeze(0)
            init_betas = torch.tensor(mean_params['shape'], dtype=torch.float32).unsqueeze(0)
            init_cam = torch.tensor(mean_params['cam'], dtype=torch.float32).unsqueeze(0)
        self.register_buffer('init_body_pose', init_body_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x):
        batch_size = x.shape[0]
        x = einops.rearrange(x, 'b c h w -> b (h w) c')

        init_body_pose = self.init_body_pose.expand(batch_size, -1)
        init_betas = self.init_betas.expand(batch_size, -1)
        init_cam = self.init_cam.expand(batch_size, -1)

        token = torch.zeros(batch_size, 1, 1).to(x.device)
        token_out = self.transformer(token, context=x).squeeze(1)

        pred_pose = self.decpose(token_out) + init_body_pose
        pred_shape = self.decshape(token_out) + init_betas
        pred_cam = self.deccam(token_out) + init_cam

        return pred_pose, pred_shape, pred_cam
