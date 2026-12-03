from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class MultiPromptConditioning:
    cond_BD: torch.Tensor
    cond_BD_gss: torch.Tensor
    ca_kv: tuple
    bs: int
    n_prompts: int
    per_branch_B: int


class InfinityEditor:
    def __init__(
        self,
        model,
        vae,
        text_encoder,
        text_tokenizer,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Initialize with pre-loaded Infinity models.

        Args:
            model: Infinity transformer model
            vae: Visual tokenizer (VAE) model
            text_encoder: T5 text encoder
            text_tokenizer: T5 tokenizer
            device: Device for computation
            dtype: Data type for computation
        """
        # Store model handles and basic runtime settings.
        self.model = model
        self.vae = vae
        self.text_encoder = text_encoder
        self.text_tokenizer = text_tokenizer
        self.device = device
        self.dtype = dtype

        # Put models in eval mode
        self.model.eval()
        self.vae.eval()
        self.text_encoder.eval()

    def encode_text(self, prompts: Union[str, List[str]]) -> Tuple:
        """
        Encode text prompts into text condition tuples.

        Args:
            prompts: Single prompt or list of prompts

        Returns:
            Tuple of (kv_compact, lens, cu_seqlens, max_seqlen)
        """
        # Tokenize prompts and build compact text features.
        if isinstance(prompts, str):
            prompts = [prompts]

        tokens = self.text_tokenizer(
            text=prompts,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = tokens.input_ids.to(self.device)
        mask = tokens.attention_mask.to(self.device)

        with torch.no_grad():
            text_features = self.text_encoder(input_ids=input_ids, attention_mask=mask)[
                "last_hidden_state"
            ].float()

        lens: List[int] = mask.sum(dim=-1).tolist()
        cu_seqlens = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
        max_seqlen = max(lens)

        # Compact the features
        kv_compact = []
        for len_i, feat_i in zip(lens, text_features.unbind(0)):
            kv_compact.append(feat_i[:len_i])
        kv_compact = torch.cat(kv_compact, dim=0)

        return (kv_compact, lens, cu_seqlens, max_seqlen)

    def _prepare_text_conditioning(
        self,
        text_cond: Tuple,
    ) -> Tuple[torch.Tensor, Tuple]:
        """
        Prepare text conditioning for the model.

        Args:
            text_cond: Text condition tuple from encode_text

        Returns:
            Tuple of (cond_BD, ca_kv) for the model
        """
        # Project text features into conditioning tensors for the transformer.
        kv_compact, lens, cu_seqlens, max_seqlen = text_cond

        # Normalize and project
        kv_compact_norm = self.model.text_norm(kv_compact)
        cond_BD = self.model.text_proj_for_sos(
            (kv_compact_norm, cu_seqlens, max_seqlen)
        )
        kv_compact_proj = self.model.text_proj_for_ca(kv_compact_norm)
        ca_kv = (kv_compact_proj, cu_seqlens, max_seqlen)

        # Get adaptive layer norm conditioning
        with torch.amp.autocast("cuda", enabled=False):
            cond_BD_gss = self.model.shared_ada_lin(cond_BD.float()).float()

        return cond_BD, cond_BD_gss, ca_kv

    def _forward_blocks(
        self,
        x: torch.Tensor,
        cond_BD_gss: torch.Tensor,
        ca_kv: Tuple,
        scale_schedule: List[Tuple[int, int, int]],
        scale_idx: int,
        cfg_insertion_layers: Optional[List[int]] = None,
        cfg_scale: float = 1.0,
        B: int = 1,
    ) -> torch.Tensor:
        """
        Run forward pass through transformer blocks for a single scale.

        Args:
            x: Input hidden states [B, L, C] (or [2B, L, C] when using CFG)
            cond_BD_gss: Conditioning tensor
            ca_kv: Cross-attention key-value tuple
            scale_schedule: Full scale schedule
            scale_idx: Current scale index
            cfg_insertion_layers: Optional list of absolute layer indices at which
                to apply intermediate CFG merging (matching Infinity's pattern).
                When provided, at each specified layer the hidden states are merged:
                ``feat = cfg * feat[:B] + (1-cfg) * feat[B:]`` then re-duplicated.
            cfg_scale: CFG guidance scale, used only with cfg_insertion_layers.
            B: Real batch size (without CFG duplication), used to split pos/neg.

        Returns:
            Output hidden states [B, L, C] (or [2B, L, C])
        """
        # Update attention refinement state with the current scale index.
        if hasattr(self, "_attn_refine_state") and self._attn_refine_state is not None:
            self._attn_refine_state.scale_idx = scale_idx

        # Get attention function if using flex attention
        attn_fn = None
        if self.model.use_flex_attn:
            attn_fn = self.model.attn_fn_compile_dict.get(
                tuple(scale_schedule[: (scale_idx + 1)]), None
            )

        if cfg_insertion_layers is None:
            cfg_insertion_layers = []

        # Run through blocks
        # Handle both cases: num_block_chunks == 1 (uses self.blocks) and > 1 (uses self.block_chunks)
        feat = x
        layer_idx = 0
        with torch.amp.autocast("cuda", dtype=self.dtype):
            if self.model.num_block_chunks == 1:
                # When num_block_chunks == 1, model uses self.blocks (flat ModuleList)
                for block_idx, block in enumerate(self.model.blocks):
                    # Add level embedding
                    if self.model.add_lvl_embeding_only_first_block and block_idx == 0:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )
                    if not self.model.add_lvl_embeding_only_first_block:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )

                    feat = block(
                        x=feat,
                        cond_BD=cond_BD_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=self.model.rope2d_freqs_grid,
                        scale_ind=scale_idx,
                    )

                    # Intermediate-layer CFG (matching Infinity L733-736)
                    if cfg_scale != 1.0 and layer_idx in cfg_insertion_layers:
                        feat = cfg_scale * feat[:B] + (1 - cfg_scale) * feat[B:]
                        feat = torch.cat((feat, feat), dim=0)
                    layer_idx += 1
            else:
                # When num_block_chunks > 1, model uses self.block_chunks (MultipleLayers wrappers)
                for block_idx, block_chunk in enumerate(self.model.block_chunks):
                    # Add level embedding
                    if self.model.add_lvl_embeding_only_first_block and block_idx == 0:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )
                    if not self.model.add_lvl_embeding_only_first_block:
                        feat = self.model.add_lvl_embeding(
                            feat, scale_idx, scale_schedule
                        )

                    # Run through each module in the chunk
                    for module in block_chunk.module:
                        feat = module(
                            x=feat,
                            cond_BD=cond_BD_gss,
                            ca_kv=ca_kv,
                            attn_bias_or_two_vector=None,
                            attn_fn=attn_fn,
                            scale_schedule=scale_schedule,
                            rope2d_freqs_grid=self.model.rope2d_freqs_grid,
                            scale_ind=scale_idx,
                        )

                        # Intermediate-layer CFG (matching Infinity L733-736)
                        if cfg_scale != 1.0 and layer_idx in cfg_insertion_layers:
                            feat = cfg_scale * feat[:B] + (1 - cfg_scale) * feat[B:]
                            feat = torch.cat((feat, feat), dim=0)
                        layer_idx += 1

        return feat

    def _get_logits(
        self,
        hidden: torch.Tensor,
        cond_BD: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get logits from hidden states.

        Args:
            hidden: Hidden states [B, L, C]
            cond_BD: Conditioning tensor

        Returns:
            Logits [B, L, V] or [B, L, D, 2] for bit labels
        """
        # Delegate logits computation to the model head.
        return self.model.get_logits(hidden, cond_BD)

    def _enable_kv_caching(self, enable: bool = True):
        """Enable or disable KV caching in attention blocks."""
        # Toggle KV caching for inference speedups.
        for b in self.model.unregistered_blocks:
            from infinity.models.basic import CrossAttnBlock

            attn = b.sa if isinstance(b, CrossAttnBlock) else b.attn
            attn.kv_caching(enable)
