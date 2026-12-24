import torch
import torch.nn as nn
from typing import Optional, Tuple, Union
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention
from transformers import GPT2LMHeadModel


class CustomGPT2Attention(GPT2Attention):
    """GPT2Attention with LoRA adapters on Q, K, V projections.

    LoRA: W_eff = W_orig + (alpha / rank) * B @ A
    - A: (d_model -> rank), initialized N(0, 0.02)
    - B: (rank -> d_model), initialized to zeros
    - Only A and B are trainable; original weights are frozen.
    """

    def __init__(self, config, rank, alpha):
        super().__init__(config)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Freeze original attention weights
        for param in self.parameters():
            param.requires_grad = False

        d_model = config.n_embd

        # LoRA adapters for Q, K, V (applied to c_attn output slices)
        self.lora_q_A = nn.Linear(d_model, rank, bias=False)
        self.lora_q_B = nn.Linear(rank, d_model, bias=False)
        self.lora_k_A = nn.Linear(d_model, rank, bias=False)
        self.lora_k_B = nn.Linear(rank, d_model, bias=False)
        self.lora_v_A = nn.Linear(d_model, rank, bias=False)
        self.lora_v_B = nn.Linear(rank, d_model, bias=False)

        # Init: A ~ N(0, 0.02), B = 0  -> LoRA contribution is 0 at start
        for A in (self.lora_q_A, self.lora_k_A, self.lora_v_A):
            nn.init.normal_(A.weight, std=0.02)
        for B in (self.lora_q_B, self.lora_k_B, self.lora_v_B):
            nn.init.zeros_(B.weight)

        # Only LoRA adapters are trainable
        for layer in (self.lora_q_A, self.lora_q_B,
                      self.lora_k_A, self.lora_k_B,
                      self.lora_v_A, self.lora_v_B):
            for param in layer.parameters():
                param.requires_grad = True

    def forward(
        self,
        hidden_states: Optional[Tuple[torch.FloatTensor]],
        layer_past: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor]], ...]:

        if encoder_hidden_states is not None:
            if not hasattr(self, "q_attn"):
                raise ValueError(
                    "If class is used as cross attention, the weights `q_attn` have to be defined. "
                    "Please make sure to instantiate class with `GPT2Attention(..., is_cross_attention=True)`."
                )
            query = self.q_attn(hidden_states)
            key, value = self.c_attn(encoder_hidden_states).split(self.split_size, dim=2)
            attention_mask = encoder_attention_mask
        else:
            # === Original QKV projection ===
            qkv = self.c_attn(hidden_states)
            query, key, value = qkv.split(self.split_size, dim=2)

            # === LoRA contributions (added to Q, K, V) ===
            query = query + self.lora_q_B(self.lora_q_A(hidden_states)) * self.scaling
            key   = key   + self.lora_k_B(self.lora_k_A(hidden_states)) * self.scaling
            value = value + self.lora_v_B(self.lora_v_A(hidden_states)) * self.scaling

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key   = self._split_heads(key,   self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        if layer_past is not None:
            past_key, past_value = layer_past
            key   = torch.cat((past_key,   key),   dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        if use_cache is True:
            present = (key, value)
        else:
            present = None

        if self.reorder_and_upcast_attn:
            attn_output, attn_weights = self._upcast_and_reordered_attn(
                query, key, value, attention_mask, head_mask
            )
        else:
            attn_output, attn_weights = self._attn(
                query, key, value, attention_mask, head_mask
            )

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)

        return outputs

    class GPT2_LoRA(GPT2LMHeadModel):
        """GPT2 with LoRA adapters replacing all attention layers."""

        def __init__(self, *model_args, rank, alpha, **model_kwargs):
            super().__init__(*model_args, **model_kwargs)
            self.rank = rank
            self.alpha = alpha

            # Replace each attention block with CustomGPT2Attention,
            # preserving the pre-trained weights.
            for block in self.transformer.h:
                original_attn = block.attn
                new_attn = CustomGPT2Attention(
                    self.config, rank=rank, alpha=alpha
                )
                # Copy original weights (c_attn, c_proj, etc.) into the new module
                new_attn.load_state_dict(original_attn.state_dict(), strict=False)
                block.attn = new_attn

            # Freeze everything except LoRA adapters
            for name, param in self.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)