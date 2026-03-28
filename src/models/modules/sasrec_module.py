from typing import Dict, Optional, Union, Tuple
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from lightning import LightningModule

from src.data.loading.components.interfaces import SequenceData
from src.models.components.network_blocks.sasrec import SASRec


class SASRecModule(LightningModule):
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
        loss_function: Optional[nn.Module] = None,
        optimizer: Optional[Dict] = None,
        scheduler: Optional[Dict] = None,
        evaluator: Optional[Dict] = None,
    ) -> None:
        """
        Initialize the SASRecModule for sequential recommendation.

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
            loss_function: Loss function to use for training
            optimizer: Optimizer configuration
            scheduler: Learning rate scheduler configuration
            evaluator: Evaluator configuration
        """
        super().__init__()

        self.save_hyperparameters(ignore=['loss_function'])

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

        self.loss_function = loss_function or CrossEntropyLoss(ignore_index=padding_idx)
        self.optimizer_config = optimizer
        self.scheduler_config = scheduler
        self.evaluator_config = evaluator

        # Initialize evaluator if provided
        if self.evaluator_config:
            self.evaluator = self._build_evaluator(self.evaluator_config)

    def _build_evaluator(self, evaluator_config: Dict) -> nn.Module:
        """Build the evaluator from configuration."""
        from src.utils.evaluation import get_evaluator
        return get_evaluator(evaluator_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_all_hiddens: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass of the SASRec model.

        Args:
            input_ids: Batch of input sequences
            attention_mask: Mask indicating valid positions in sequences
            return_all_hiddens: Whether to return all hidden states

        Returns:
            Tuple containing outputs from the SASRec model
        """
        return self.sasrec_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_all_hiddens=return_all_hiddens
        )

    def training_step(self, batch: SequenceData, batch_idx: int) -> torch.Tensor:
        """Training step for SASRec model."""
        input_ids = batch.transformed_features['input_ids']
        labels = batch.transformed_features['labels']
        attention_mask = batch.transformed_features.get('attention_mask')

        # Forward pass
        sequence_output, _, _ = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_all_hiddens=False
        )

        # Compute loss
        logits = sequence_output
        loss = self.loss_function(logits.view(-1, self.hparams.item_vocab_size), labels.view(-1))

        self.log('train_loss', loss, prog_bar=True, logger=True, sync_dist=True)
        return loss

    def validation_step(self, batch: SequenceData, batch_idx: int) -> Dict:
        """Validation step for SASRec model."""
        input_ids = batch.transformed_features['input_ids']
        labels = batch.transformed_features['labels']
        attention_mask = batch.transformed_features.get('attention_mask')

        # Forward pass
        sequence_output, _, _ = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_all_hiddens=False
        )

        # Compute loss
        logits = sequence_output
        loss = self.loss_function(logits.view(-1, self.hparams.item_vocab_size), labels.view(-1))

        # Compute metrics if evaluator is available
        metrics = {'val_loss': loss}
        if hasattr(self, 'evaluator'):
            eval_metrics = self.evaluator(logits, labels)
            metrics.update(eval_metrics)

        self.log_dict(metrics, prog_bar=True, logger=True, sync_dist=True)
        return metrics

    def test_step(self, batch: SequenceData, batch_idx: int) -> Dict:
        """Test step for SASRec model."""
        input_ids = batch.transformed_features['input_ids']
        labels = batch.transformed_features.get('labels')
        attention_mask = batch.transformed_features.get('attention_mask')

        # Forward pass
        sequence_output, _, _ = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_all_hiddens=False
        )

        # Compute metrics if evaluator is available
        metrics = {}
        if labels is not None:
            logits = sequence_output
            loss = self.loss_function(logits.view(-1, self.hparams.item_vocab_size), labels.view(-1))
            metrics['test_loss'] = loss

        if hasattr(self, 'evaluator') and labels is not None:
            eval_metrics = self.evaluator(logits, labels)
            metrics.update(eval_metrics)

        self.log_dict(metrics, logger=True, sync_dist=True)
        return metrics

    def predict_step(self, batch: SequenceData, batch_idx: int, dataloader_idx: int = 0) -> Dict:
        """Predict step for SASRec model (generates item embeddings)."""
        input_ids = batch.transformed_features['input_ids']
        attention_mask = batch.transformed_features.get('attention_mask')

        # Forward pass to get sequence embeddings
        sequence_output, _, _ = self(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_all_hiddens=False
        )

        # Get the last hidden state as sequence representation
        sequence_representation = sequence_output[:, -1, :]

        # If we need individual item embeddings (for inference)
        if hasattr(batch, 'item_ids'):
            # Get embeddings for specific item IDs
            item_embeddings = self.sasrec_model.get_item_embedding(batch.item_ids)
            return {
                'item_ids': batch.item_ids,
                'item_embeddings': item_embeddings,
                'sequence_representation': sequence_representation
            }
        else:
            return {
                'sequence_representation': sequence_representation
            }

    def configure_optimizers(self) -> Union[Dict, Tuple[List[Dict], List[Dict]]]:
        """Configure optimizers and schedulers."""
        from src.utils.optimizers import get_optimizer, get_scheduler

        optimizer = get_optimizer(self.optimizer_config, self.parameters())

        if self.scheduler_config is None:
            return optimizer

        scheduler = get_scheduler(self.scheduler_config, optimizer)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': self.scheduler_config.get('monitor', 'val_loss'),
                'interval': self.scheduler_config.get('interval', 'epoch'),
                'frequency': self.scheduler_config.get('frequency', 1),
            }
        }

    def get_item_embeddings(self) -> torch.Tensor:
        """Get all item embeddings from the model."""
        return self.sasrec_model.get_item_embeddings()