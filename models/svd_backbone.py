# SPDX-FileCopyrightText: Copyright (c) 2025 Centre for Research and Technology Hellas
# and University of Amsterdam. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
SVD-based CLIP Backbone for SPAI
Combines Effort's SVD method with SPAI's CLIPBackbone
"""

import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import clip

logger = logging.getLogger(__name__)


CLIP_MEAN: tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)


class Hook:
    def __init__(self, name, module):
        self.name = name
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.input = input
        self.output = output

    def close(self):
        self.hook.remove()


class SVDResidualLinear(nn.Module):
    """SVD-decomposed residual linear layer, from Effort method"""
    def __init__(self, in_features, out_features, r, bias=True, init_weight=None, device='cuda'):
        super(SVDResidualLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r  # Keep first r singular values (main weights)

        # Main weights (fixed, not trainable)
        # Correct approach 1 (recommended): use zeros + copy, automatically on correct device
        self.weight_main = nn.Parameter(
            torch.zeros(out_features, in_features, device=device, dtype=torch.float16),
            requires_grad=False
        )
        if init_weight is not None:
            self.weight_main.data.copy_(init_weight)
        else:
            nn.init.kaiming_uniform_(self.weight_main, a=math.sqrt(5))

        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device))
        else:
            self.register_parameter('bias', None)
        
        # SVD residual components (trainable)
        self.S_residual = None
        self.U_residual = None
        self.V_residual = None

    @property
    def weight(self) -> torch.Tensor:
        """Provide nn.Linear-like interface, compatible with modules that need direct weight access"""
        device = self.weight_main.device  # Key: use weight_main as reference
        dtype = self.weight_main.dtype  # Original dtype (usually half)

        if self.S_residual is not None:
            # Force move residual three matrices to correct device and type (critical!)
            U = self.U_residual.to(device=device, dtype=dtype)
            S = self.S_residual.to(device=device, dtype=dtype)
            V = self.V_residual.to(device=device, dtype=dtype)
            if not torch.isfinite(S).all():
                logger.warning(
                    f"S_residual contains non-finite values in layer {self}:\n"
                    f"  inf  = {torch.isinf(S).any().item()}\n"
                    f"  -inf = {(S == -float('inf')).any().item()}\n"
                    f"  nan  = {torch.isnan(S).any().item()}\n"
                    f"  max  = {S.max().item():.2e}\n"
                    f"  min  = {S.min().item():.2e}\n"
                    f"  first 10 values: {S.flatten()[:10].cpu().tolist()}"
                )
            # Efficient reconstruction: avoid torch.diag allocating large matrix
            residual_weight = torch.einsum('ij,j,jk->ik', U, S, V)  # 3-5x faster than diag
            # residual_weight = (U @ torch.diag_embed(S) @ V)  # Alternative, old approach

            weight = self.weight_main + residual_weight
        else:
            weight = self.weight_main

        # ====== Below is autocast compatibility, keep but simplified ======
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()  # 2024+ recommended approach, automatically supports bf16
            if weight.dtype != target_dtype:
                weight = weight.to(dtype=target_dtype)

        return weight


    def forward(self, x):
        weight = self.weight
        bias = self.bias

        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)

        return F.linear(x, weight, bias)


# Only modify these places!!!

def replace_with_svd_residual(module, r):
    if isinstance(module, nn.Linear):
        device = module.weight.device  # ← Key: remember original device
        dtype = module.weight.dtype  # ← Remember original dtype (usually half)

        in_features = module.in_features
        out_features = module.out_features
        bias = module.bias is not None

        # Create new module
        new_module = SVDResidualLinear(in_features, out_features, r, bias=bias)

        # Copy original weights (already on correct device)
        new_module.weight_main.data.copy_(module.weight.data)
        if bias and module.bias is not None:
            new_module.bias.data.copy_(module.bias.data)

        # SVD decomposition (force on correct device + float32 computation)
        weight_4svd = module.weight.data.float()  # Convert to fp32 for SVD
        U, S, Vh = torch.linalg.svd(weight_4svd, full_matrices=False)

        r = min(r, len(S))

        # Main components (fixed)
        weight_main = (U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]).to(dtype).to(device)
        new_module.weight_main.data.copy_(weight_main)

        # Residual components (trainable)
        if len(S) > r:
            U_res = U[:, r:].to(dtype).to(device)
            #S_res = S[r:].to(dtype).to(device)
            Vh_res = Vh[r:, :].to(dtype).to(device)

            # 关键三连：残差奇异值必须大幅缩放 + clamp 防止负值
            S_res = S[r:].to(dtype).to(device)
            # 1. 缩放到非常小（原始残差奇异值通常是噪声，直接训练会爆炸）
            # S_res = S_res_raw / S_res_raw.max() * 1e-4  # 推荐 1e-4 ~ 1e-3
            # # 2. 强制 clamp 防止变成负数（奇异值必须 ≥0）
            # S_res = S_res.clamp(min=1e-8,max=1e-3)
            # S_res = S_res.clamp(min=1e-8, max=1e-3)

            new_module.U_residual = nn.Parameter(U_res.contiguous())
            new_module.S_residual = nn.Parameter(S_res.contiguous())
            new_module.V_residual = nn.Parameter(Vh_res.contiguous())
        else:
            new_module.U_residual = new_module.S_residual = new_module.V_residual = None

        return new_module
    return module


def apply_svd_to_clip_self_attn(model, r, target_dtype: torch.dtype | None = None):
    """Apply SVD decomposition to CLIP model's self_attn layers"""
    for name, module in model.named_children():
        if 'self_attn' in name or 'attn' in name:
            # Replace nn.Linear layers in self_attn
            for sub_name, sub_module in module.named_modules():
                if isinstance(sub_module, nn.Linear):
                    # Get parent module
                    parent_module = module
                    sub_module_names = sub_name.split('.')
                    for module_name in sub_module_names[:-1]:
                        parent_module = getattr(parent_module, module_name)
                    # Replace with SVD version
                    setattr(parent_module, sub_module_names[-1], replace_with_svd_residual(sub_module, r))
                    parent_module.to('cuda')
        else:
            # Recursively apply to child modules
            apply_svd_to_clip_self_attn(module, r)
    
    # Set parameter trainability
    for param_name, param in model.named_parameters():
        if any(x in param_name for x in ['S_residual', 'U_residual', 'V_residual']):
            param.requires_grad = True
        else:
            param.requires_grad = False

    if target_dtype is not None:
        cast_svd_linear_modules_dtype(model, target_dtype)
    
    return model


def cast_svd_linear_modules_dtype(module: nn.Module, dtype: torch.dtype) -> None:
    """Recursively cast all SVDResidualLinear params to the desired dtype."""
    for child in module.modules():
        if isinstance(child, SVDResidualLinear):
            child.weight_main.data = child.weight_main.data.to(dtype)
            if child.bias is not None:
                child.bias.data = child.bias.data.to(dtype)
            if isinstance(child.S_residual, nn.Parameter):
                child.S_residual.data = child.S_residual.data.to(dtype)
            if isinstance(child.U_residual, nn.Parameter):
                child.U_residual.data = child.U_residual.data.to(dtype)
            if isinstance(child.V_residual, nn.Parameter):
                child.V_residual.data = child.V_residual.data.to(dtype)


class CLIPBackboneWithSVD(nn.Module):
    """CLIP Backbone with SVD decomposition for SPAI"""
    def __init__(
        self,
        clip_model: str = "ViT-B/16",
        device: str = "cpu",
        svd_rank: int = 768,  # SVD rank to keep, default keeps most (ViT-B/16 embed_dim is 768)
        use_svd: bool = True,
        apply_svd_on_init: bool = True
    ) -> None:
        super().__init__()
        self.use_svd = use_svd
        self.clip_model = clip_model
        self._svd_rank = svd_rank
        self._svd_applied = False

        # Load CLIP model
        self.clip, self.preprocess = clip.load(clip_model, device=device)
        
        if self.use_svd and apply_svd_on_init:
            self._apply_svd_internal(svd_rank, device)
        elif not self.use_svd:
            for _, param in self.clip.named_parameters():
                param.requires_grad = False

        # Register hooks to get intermediate layer outputs
        self.hooks = [
            Hook(name, module)
            for name, module in self.clip.visual.named_modules()
            if "ln_2" in name
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process image batch and return intermediate layer features"""
        # Ensure LayerNorm parameters are always FP32 (CLIP requirement)
        if self.clip.visual.transformer.resblocks[1].ln_1.weight.dtype != torch.float32:
            for m in self.clip.modules():
                if isinstance(m, clip.model.LayerNorm):
                    m.float()

        self.clip.encode_image(x)
        # Get all hook outputs and stack
        hook_outputs = [h.output for h in self.hooks]
        if len(hook_outputs) > 0:
            x = torch.stack(hook_outputs, dim=2)[1:, :, :, :]  # Skip first (might be CLS token)
            x = torch.permute(x, (1, 2, 0, 3))  # B x N x L x D
        else:
            # If no hooks, return pooled output
            x = self.clip.visual(x)
            x = x.unsqueeze(1).unsqueeze(2)  # B x 1 x 1 x D

        return x

    def _apply_svd_internal(self, svd_rank: int, device: str) -> None:
        if self._svd_applied or not self.use_svd:
            return

        logger.info(f"Applying SVD to CLIP backbone with rank={svd_rank}")
        target_dtype = None
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            target_dtype = torch.float16
        self.clip.visual = apply_svd_to_clip_self_attn(self.clip.visual, r=svd_rank, target_dtype=target_dtype)

        num_param = sum(p.numel() for p in self.clip.visual.parameters() if p.requires_grad)
        num_total_param = sum(p.numel() for p in self.clip.visual.parameters())
        logger.info(f'CLIP Backbone - Total parameters: {num_total_param:,}, Trainable parameters: {num_param:,} ({num_param/num_total_param*100:.2f}%)')
        self._svd_applied = True

    def apply_svd(self, svd_rank: int | None = None, device: str = "cpu") -> None:
        if not self.use_svd:
            return
        rank = svd_rank or self._svd_rank
        self._apply_svd_internal(rank, device)

    def load_pretrained_effort(self, checkpoint_path: str):
        """Load Effort pretrained weights"""
        logger.info(f"Loading Effort pretrained weights from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # Effort的checkpoint可能包含'model'键
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # Try to load weights (may need key name mapping)
        model_dict = self.clip.visual.state_dict()
        pretrained_dict = {}
        
        for k, v in state_dict.items():
            # Handle different key name formats
            if 'vision_model' in k:
                k = k.replace('vision_model.', '')
            if k in model_dict and v.shape == model_dict[k].shape:
                pretrained_dict[k] = v
        
        model_dict.update(pretrained_dict)
        self.clip.visual.load_state_dict(model_dict, strict=False)
        logger.info(f"Loaded {len(pretrained_dict)} parameters from Effort checkpoint")

