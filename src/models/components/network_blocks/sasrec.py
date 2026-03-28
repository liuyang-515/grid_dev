import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.dropout_rate = dropout_rate

        assert self.head_size * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, _ = query.size()

        # Project and split heads
        query = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        key = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)
        value = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)

        # Scaled dot-product attention
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_size, dtype=torch.float32))

        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e9)

        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # Apply attention
        context = torch.matmul(attention_probs, value)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        context = self.out_proj(context)

        return context, attention_probs


class FeedForwardNetwork(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.dense1 = nn.Linear(hidden_size, intermediate_size)
        self.dense2 = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dense1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.dense2(x)
        x = self.dropout(x)
        x = self.layer_norm(x + residual)
        return x


class TransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.attention = MultiHeadAttention(hidden_size, num_heads, attention_dropout_rate)
        self.feed_forward = FeedForwardNetwork(hidden_size, intermediate_size, dropout_rate)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Self-attention
        residual = hidden_states
        hidden_states = self.layer_norm(hidden_states)
        attention_output, attention_probs = self.attention(
            hidden_states, hidden_states, hidden_states, attention_mask
        )
        attention_output = self.dropout(attention_output)
        hidden_states = residual + attention_output

        # Feed forward
        hidden_states = self.feed_forward(hidden_states)

        return hidden_states, attention_probs


class SASRec(nn.Module):
    def __init__(
        self,
        item_vocab_size: int,
        hidden_size: int = 256,
        num_attention_heads: int = 2,
        num_hidden_layers: int = 2,
        intermediate_size: int = 512,
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        max_seq_length: int = 50,
        initializer_range: float = 0.02,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.item_vocab_size = item_vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.max_seq_length = max_seq_length
        self.padding_idx = padding_idx

        # Embeddings
        self.item_embeddings = nn.Embedding(item_vocab_size, hidden_size, padding_idx=padding_idx)
        self.position_embeddings = nn.Embedding(max_seq_length, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(hidden_dropout_prob)

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerLayer(
                hidden_size=hidden_size,
                num_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                dropout_rate=hidden_dropout_prob,
                attention_dropout_rate=attention_probs_dropout_prob,
            )
            for _ in range(num_hidden_layers)
        ])

        # Initialization
        self.init_weights(initializer_range)

    def init_weights(self, initializer_range: float = 0.02):
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) > 1:
                nn.init.normal_(param, mean=0.0, std=initializer_range)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_all_hiddens: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        batch_size, seq_len = input_ids.size()

        # Create position IDs
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, seq_len)

        # Get embeddings
        item_embeddings = self.item_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)

        hidden_states = item_embeddings + position_embeddings
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        # Create attention mask
        if attention_mask is None:
            attention_mask = (input_ids != self.padding_idx).long()

        # Expand attention mask to shape (batch_size, 1, seq_len, seq_len)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -1e9

        # Apply transformer layers
        all_hidden_states = ()
        all_attentions = ()
        for i, layer_module in enumerate(self.layers):
            if return_all_hiddens:
                all_hidden_states = all_hiddens_states + (hidden_states,)

            layer_outputs = layer_module(
                hidden_states,
                attention_mask=extended_attention_mask,
            )
            hidden_states, attention_probs = layer_outputs

            if return_all_hiddens:
                all_attentions = all_attentions + (attention_probs,)

        if return_all_hiddens:
            all_hidden_states = all_hiddens_states + (hidden_states,)

        return hidden_states, all_hidden_states, all_attentions

    def get_item_embeddings(self) -> torch.Tensor:
        """Get all item embeddings (excluding padding token)."""
        return self.item_embeddings.weight[1:]

    def get_item_embedding(self, item_id: torch.Tensor) -> torch.Tensor:
        """Get embedding for specific item IDs."""
        return self.item_embeddings(item_id)