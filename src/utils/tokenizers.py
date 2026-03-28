from typing import List, Optional, Dict
import torch
from transformers import PreTrainedTokenizerBase


class ItemIdTokenizer:
    """
    Simple tokenizer for item IDs that converts sequences to tensors with padding.
    """
    def __init__(self, padding_idx: int = 0, item_vocab_size: Optional[int] = None):
        self.padding_idx = padding_idx
        self.item_vocab_size = item_vocab_size
        self.special_tokens = {'pad_token': '[PAD]'}
        self.special_token_ids = {'pad_token': padding_idx}

    def __call__(self, text: List[List[int]], **kwargs) -> Dict[str, torch.Tensor]:
        """
        Convert list of item sequences to tensor with padding.

        Args:
            text: List of sequences, each sequence is a list of item IDs

        Returns:
            Dictionary containing input_ids and attention_mask tensors
        """
        max_length = kwargs.get('max_length', None)
        padding = kwargs.get('padding', False)
        truncation = kwargs.get('truncation', False)

        # Convert to tensors
        input_ids = []
        for sequence in text:
            seq_tensor = torch.tensor(sequence, dtype=torch.long)
            if truncation and max_length and len(seq_tensor) > max_length:
                seq_tensor = seq_tensor[-max_length:]
            input_ids.append(seq_tensor)

        # Pad sequences if needed
        if padding or (max_length is not None and any(len(seq) < max_length for seq in input_ids)):
            padding_length = max_length if max_length else max(len(seq) for seq in input_ids)
            padded_input_ids = []
            attention_mask = []

            for seq in input_ids:
                pad_len = padding_length - len(seq)
                padded_seq = torch.cat([seq, torch.full((pad_len,), self.padding_idx, dtype=torch.long)])
                padded_input_ids.append(padded_seq)
                attention_mask.append(torch.cat([torch.ones(len(seq), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)]))

            input_ids_tensor = torch.stack(padded_input_ids)
            attention_mask_tensor = torch.stack(attention_mask)
        else:
            input_ids_tensor = torch.stack(input_ids)
            attention_mask_tensor = torch.ones_like(input_ids_tensor)

        return {
            'input_ids': input_ids_tensor,
            'attention_mask': attention_mask_tensor
        }

    def encode(self, item_sequence: List[int], **kwargs) -> List[int]:
        """Encode a single item sequence (noop implementation)."""
        return item_sequence

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> List[int]:
        """Decode a sequence of IDs back to item IDs."""
        if skip_special_tokens:
            return [id for id in ids if id != self.padding_idx]
        return ids

    @property
    def pad_token(self) -> str:
        return self.special_tokens['pad_token']

    @property
    def pad_token_id(self) -> int:
        return self.special_token_ids['pad_token']

    def get_vocab_size(self) -> int:
        """Get vocabulary size if known."""
        if self.item_vocab_size is None:
            raise ValueError("item_vocab_size was not set during initialization")
        return self.item_vocab_size


def get_tokenizer(tokenizer_config: Dict) -> PreTrainedTokenizerBase:
    """
    Factory function to get tokenizer based on configuration.
    """
    tokenizer_type = tokenizer_config.get('type', 'item_id')

    if tokenizer_type == 'item_id':
        return ItemIdTokenizer(
            padding_idx=tokenizer_config.get('padding_idx', 0),
            item_vocab_size=tokenizer_config.get('item_vocab_size')
        )
    elif tokenizer_type == 'huggingface':
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=tokenizer_config['pretrained_model_name_or_path'],
            **tokenizer_config.get('kwargs', {})
        )
    else:
        raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")