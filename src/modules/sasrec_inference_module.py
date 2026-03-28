from typing import Dict, Optional, Union
import torch
from torch import nn
from lightning import LightningModule

from src.data.loading.components.interfaces import ItemData
from src.models.components.network_blocks.sasrec import SASRec
from src.models.components.interfaces import OneKeyPerPredictionOutput


class SASRecInferenceModule(LightningModule):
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
        padding_idx: int = 0,
        model_input_map: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> None:
        """
        Initialize the SASRecInferenceModule for generating item embeddings.

        This module is used to compute item embeddings using a pre-trained SASRec model.
        It can be used to generate embeddings for all items in the vocabulary, which
        can then be used to generate semantic IDs.

        Args:
            item_vocab_size: Size of the item vocabulary
            hidden_size: Hidden size of the transformer model
            num_attention_heads: Number of attention heads
            num_hidden_layers: Number of transformer layers
            intermediate_size: Size of the intermediate layer in feed forward network
            hidden_dropout_prob: Dropout probability for hidden layers
            attention_probs_dropout_prob: Dropout probability for attention layers
            max_seq_length: Maximum sequence length
            padding_idx: Index for padding tokens
            model_input_map: Mapping from feature names to input names expected by the model
        """
        super().__init__()

        self.save_hyperparameters()

        self.sasrec_model = SASRec(
            item_vocab_size=item_vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            intermediate_size=intermediate_size,
            hidden_dropout_prob=hidden_dropout_prob,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            max_seq_length=max_seq_length,
            padding_idx=padding_idx,
        )

        # Freeze the model for inference
        for param in self.sasrec_model.parameters():
            param.requires_grad = False

        self.model_input_map = model_input_map or {
            'item_ids': 'input_ids'
        }

    def forward(self, model_input: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Get item embeddings from the SASRec model.

        Args:
            model_input: Dictionary containing input tensors

        Returns:
            item_embeddings: The item embeddings
                Shape (batch_size, hidden_size)
        """
        # If we get item IDs directly, get their embeddings
        if 'item_ids' in model_input:
            item_ids = model_input['item_ids']
            return self.sasrec_model.get_item_embedding(item_ids)

        # If we get sequences, process them and return last hidden state
        elif 'input_ids' in model_input:
            input_ids = model_input['input_ids']
            attention_mask = model_input.get('attention_mask')

            sequence_output, _, _ = self.sasrec_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_all_hiddens=False
            )

            # Return last hidden state as sequence embedding
            return sequence_output[:, -1, :]

        else:
            raise ValueError("No valid inputs found. Need either 'item_ids' or 'input_ids'")

    def model_step(self, model_input: ItemData) -> torch.Tensor:
        """Perform model step and return embeddings."""
        # Prepare input dictionary
        input_dict = {
            input_name: model_input.transformed_features[feature_name]
            for input_name, feature_name in self.model_input_map.items()
            if feature_name in model_input.transformed_features
        }

        # If we have individual item IDs, use them directly
        if hasattr(model_input, 'item_ids'):
            input_dict['item_ids'] = model_input.item_ids

        embeddings = self(input_dict)
        return embeddings

    def predict_step(self, batch: ItemData, batch_idx: int) -> OneKeyPerPredictionOutput:
        """
        Perform a single prediction step on a batch of data.

        Save the item embeddings and the corresponding item ids
        in a OneKeyAcrossPredictionsOutput object.

        Args:
            batch: A batch of data of ItemData type.

        Returns:
            model_output: A SharedKeyAcrossPredictionsOutput object containing the item
                ids as keys and the embeddings as predictions.
        """
        embeddings = self.model_step(batch)

        # Extract item IDs
        if hasattr(batch, 'item_ids'):
            item_ids = [
                item_id.item() if isinstance(item_id, torch.Tensor) else item_id
                for item_id in batch.item_ids
            ]
        else:
            # Generate dummy IDs if not available
            item_ids = list(range(len(embeddings)))

        model_output = OneKeyPerPredictionOutput(
            keys=item_ids,
            predictions=embeddings,
            key_name="item_id",
            prediction_name="embedding",
        )
        return model_output

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, **kwargs) -> 'SASRecInferenceModule':
        """Load a pre-trained SASRec model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Extract hyperparameters from checkpoint
        hparams = checkpoint['hyper_parameters']

        # Update with any new kwargs
        hparams.update(kwargs)

        # Create module
        module = cls(**hparams)

        # Load state dict
        state_dict = checkpoint['state_dict']

        # Remove 'sasrec_model.' prefix if present
        if any(k.startswith('sasrec_model.') for k in state_dict.keys()):
            state_dict = {
                k.replace('sasrec_model.', ''): v
                for k, v in state_dict.items()
            }

        module.sasrec_model.load_state_dict(state_dict)

        return module