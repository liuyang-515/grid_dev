from typing import Dict, List, Any
import numpy as np
import torch


def filter_features_to_consider(data: Dict[str, Any], features_to_consider: List[str]) -> Dict[str, Any]:
    """Filter data to only include specified features."""
    return {k: v for k, v in data.items() if k in features_to_consider}


def convert_to_dense_numpy_array(data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """Convert sparse arrays to dense numpy arrays."""
    for key, value in data.items():
        if hasattr(value, 'toarray'):
            data[key] = value.toarray()
    return data


def convert_fields_to_tensors(data: Dict[str, Any], field_type_map: Dict[str, torch.dtype] = None) -> Dict[str, torch.Tensor]:
    """Convert numpy arrays to PyTorch tensors."""
    tensor_dict = {}
    for key, value in data.items():
        dtype = field_type_map.get(key) if field_type_map else None
        tensor_dict[key] = torch.tensor(value, dtype=dtype)
    return tensor_dict


def convert_bytes_to_string(data: Dict[str, Any], features_to_apply: List[str]) -> Dict[str, Any]:
    """Convert bytes fields to string fields."""
    for feature in features_to_apply:
        if feature in data:
            if isinstance(data[feature], bytes):
                data[feature] = data[feature].decode('utf-8', errors='ignore')
            elif isinstance(data[feature], np.ndarray) and data[feature].dtype.kind == 'S':
                data[feature] = np.char.decode(data[feature], 'utf-8', errors='ignore')
    return data


def tokenize_text_features(
    data: Dict[str, Any],
    features_to_apply: List[str],
    tokenizer_config: Dict,
) -> Dict[str, Any]:
    """Tokenize text features using specified tokenizer."""
    from src.utils.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(tokenizer_config)

    for feature in features_to_apply:
        if feature in data:
            text = data[feature]
            if not isinstance(text, list):
                text = [text]

            tokenized = tokenizer(
                text,
                max_length=tokenizer_config.get('max_length'),
                padding=tokenizer_config.get('padding', False),
                truncation=tokenizer_config.get('truncation', False),
                add_special_tokens=tokenizer_config.get('add_special_tokens', True)
            )

            data[feature] = tokenized['input_ids']
            if 'attention_mask' in tokenized:
                data[f'{feature}_mask'] = tokenized['attention_mask']

    return data


def tokenize_sequence_features(
    data: Dict[str, Any],
    features_to_apply: List[str],
    tokenizer_config: Dict,
) -> Dict[str, Any]:
    """Tokenize sequence features using item ID tokenizer."""
    from src.utils.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(tokenizer_config)

    for feature in features_to_apply:
        if feature in data:
            sequences = data[feature]
            if not isinstance(sequences, list):
                sequences = [sequences]

            tokenized = tokenizer(
                sequences,
                max_length=tokenizer_config.get('max_length'),
                padding=tokenizer_config.get('padding', False),
                truncation=tokenizer_config.get('truncation', False)
            )

            data[feature] = tokenized['input_ids']
            if 'attention_mask' in tokenized:
                data[f'{feature}_mask'] = tokenized['attention_mask']

    return data


def squeeze_tensor_in_place(data: Dict[str, Any], features_to_apply: List[str]) -> Dict[str, Any]:
    """Squeeze tensor dimensions where possible."""
    for feature in features_to_apply:
        if feature in data and hasattr(data[feature], 'squeeze'):
            data[feature] = data[feature].squeeze()
    return data


def create_sequence_attention_mask(data: Dict[str, Any], sequence_field: str, padding_idx: int = 0) -> Dict[str, Any]:
    """Create attention mask for sequence data."""
    if sequence_field in data:
        sequences = data[sequence_field]
        if isinstance(sequences, torch.Tensor):
            attention_mask = (sequences != padding_idx).long()
            data['attention_mask'] = attention_mask
    return data