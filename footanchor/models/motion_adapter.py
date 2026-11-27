"""Strict-causal six-part motion state."""

from __future__ import annotations

import torch
import torch.nn as nn


class MotionAdapter(nn.Module):
    """Factorized current-frame observations with a bounded recurrent state."""

    PART_JOINTS = (
        (0, 3, 6, 9),          # pelvis / torso
        (12, 15),              # neck / head
        (13, 16, 18, 20, 22),  # left arm / hand
        (14, 17, 19, 21, 23),  # right arm / hand
        (1, 4, 7, 10),         # left leg / foot
        (2, 5, 8, 11),         # right leg / foot
    )

    def __init__(
        self,
        patch_dim: int = 1280,
        state_dim: int = 128,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if state_dim % num_heads != 0:
            raise ValueError(
                f"state_dim={state_dim} must be divisible by num_heads={num_heads}"
            )

        self.state_dim = int(state_dim)
        self.num_parts = len(self.PART_JOINTS)

        mask = torch.zeros(self.num_parts, 24 * 6)
        for part, joints in enumerate(self.PART_JOINTS):
            for joint in joints:
                mask[part, joint * 6:(joint + 1) * 6] = 1.0
        if not torch.equal(mask.sum(dim=0), torch.ones(24 * 6)):
            raise RuntimeError("The six body parts must partition all pose coordinates")
        self.register_buffer("pose_mask", mask, persistent=True)

        self.patch_proj = nn.Linear(patch_dim, state_dim)
        self.pose_proj = nn.Linear(24 * 6, state_dim)
        self.part_embed = nn.Parameter(torch.empty(self.num_parts, state_dim))
        nn.init.normal_(self.part_embed, std=0.02)

        self.query_norm = nn.LayerNorm(state_dim)
        self.patch_norm = nn.LayerNorm(state_dim)
        self.visual_attn = nn.MultiheadAttention(
            state_dim, num_heads=num_heads, batch_first=True
        )
        self.observation_norm = nn.LayerNorm(state_dim)
        self.state_cell = nn.GRUCell(state_dim, state_dim)

        self.readout_norm = nn.LayerNorm(3 * state_dim)
        self.pose_heads = nn.ModuleList(
            [nn.Linear(3 * state_dim, 24 * 6) for _ in range(self.num_parts)]
        )
        for head in self.pose_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def initial_state(self, batch_size: int, reference: torch.Tensor) -> torch.Tensor:
        return reference.new_zeros(batch_size, self.num_parts, self.state_dim)

    def observation(
        self,
        patches: torch.Tensor,
        expert_pose: torch.Tensor,
    ) -> torch.Tensor:
        if expert_pose.shape[-1] != 24 * 6:
            raise ValueError(f"Expected [B,144] expert pose, got {tuple(expert_pose.shape)}")

        masked_pose = expert_pose[:, None, :] * self.pose_mask[None]
        query = self.part_embed[None] + self.pose_proj(masked_pose) # B, 6, 128
        patch_tokens = self.patch_norm(self.patch_proj(patches)) # B, 192, 128
        visual, _ = self.visual_attn(
            self.query_norm(query), patch_tokens, patch_tokens, need_weights=False
        )
        return self.observation_norm(query + visual) # B, 6, 128

    def step(
        self,
        patches: torch.Tensor,
        expert_pose: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = patches.shape[0]
        if state is None:
            state = self.initial_state(batch_size, patches)
        expected = (batch_size, self.num_parts, self.state_dim)
        if tuple(state.shape) != expected:
            raise ValueError(f"Expected state {expected}, got {tuple(state.shape)}")

        observation = self.observation(patches, expert_pose) #  B, 6, 128
        new_state = self.state_cell(
            observation.reshape(batch_size * self.num_parts, self.state_dim),
            state.reshape(batch_size * self.num_parts, self.state_dim),
        ).reshape(batch_size, self.num_parts, self.state_dim)
        readout = self.readout_norm(
            torch.cat((observation, new_state, new_state - state), dim=-1)
        ) # B, 6, 384
        part_delta = torch.stack(
            [head(readout[:, part]) for part, head in enumerate(self.pose_heads)],
            dim=1,
        ) # B, 6, 144
        delta = (part_delta * self.pose_mask[None]).sum(dim=1)
        return expert_pose + delta, new_state
