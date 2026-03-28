# SASRec Integration with GRID

This guide explains how to use SASRec (Self-Attentive Sequential Recommendation) model to generate item embeddings for use with the GRID framework, as an alternative to using LLMs.

## Overview

SASRec is a transformer-based sequential recommendation model that learns item embeddings from user interaction sequences. This implementation allows you to:
1. Train a SASRec model on your sequential recommendation data
2. Generate item embeddings using the trained model
3. Use these embeddings to generate semantic IDs (SIDs) using the existing GRID pipeline

## Installation

Ensure you have all required dependencies already installed for GRID:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Data Preparation

Prepare your dataset in the expected format:

```
data/
├── train/       # training sequence of user interactions
├── validation/  # validation sequence of user interactions
├── test/        # testing sequence of user interactions
└── items/       # metadata for all items (item IDs are required)
```

Each sequence should contain:
- `input_ids`: The sequence of item IDs
- `labels`: The target item IDs to predict
- `attention_mask`: Mask indicating valid positions in the sequence

### 2. Train SASRec Model

Train the SASRec model to learn item embeddings from sequential data:

```bash
python -m src.train experiment=sasrec_train_flat \
    data_dir=data/amazon_data/beauty \
    item_vocab_size=10000 \
    hidden_size=256 \
    num_attention_heads=2 \
    num_hidden_layers=2 \
    max_seq_length=50
```

Parameters:
- `item_vocab_size`: Total number of unique items in your dataset
- `hidden_size`: Dimensionality of item embeddings and transformer hidden layers
- `num_attention_heads`: Number of attention heads in the transformer layers
- `num_hidden_layers`: Number of transformer layers
- `max_seq_length`: Maximum sequence length for user interaction sequences

### 3. Generate Item Embeddings with SASRec

Run inference to generate item embeddings using the trained SASRec model:

```bash
python -m src.inference experiment=sasrec_inference_flat \
    data_dir=data/amazon_data/beauty \
    ckpt_path=outputs/2026-03-27/14-00-00/checkpoints/sasrec-epoch=05-val_loss=0.4567.ckpt \
    item_vocab_size=10000 \
    hidden_size=256 \
    num_attention_heads=2 \
    num_hidden_layers=2
```

The embeddings will be saved in `${output_dir}/pickle/merged_predictions_tensor.pt`

### 4. Train and Generate Semantic IDs (SIDs)

You can now use the generated item embeddings to train semantic ID models using the existing GRID pipeline:

```bash
# Train semantic ID centroids
python -m src.train experiment=rkmeans_train_flat \
    data_dir=data/amazon_data/beauty \
    embedding_path=outputs/2026-03-27/14-30-00/pickle/merged_predictions_tensor.pt \
    embedding_dim=256 \
    num_hierarchies=3 \
    codebook_width=256
```

Generate SIDs:

```bash
python -m src.inference experiment=rkmeans_inference_flat \
    data_dir=data/amazon_data/beauty \
    embedding_path=outputs/2026-03-27/14-30-00/pickle/merged_predictions_tensor.pt \
    embedding_dim=256 \
    num_hierarchies=3 \
    codebook_width=256 \
    ckpt_path=outputs/2026-03-27/15-00-00/checkpoints/rkmeans-epoch=10-val_loss=0.1234.ckpt
```

### 5. Train Generative Recommendation Model

Finally, you can use the generated SIDs to train the generative recommendation model:

```bash
python -m src.train experiment=tiger_train_flat \
    data_dir=data/amazon_data/beauty \
    semantic_id_path=outputs/2026-03-27/15-30-00/pickle/merged_predictions_tensor.pt \
    num_hierarchies=4
```

## Configuration Details

### SASRec Training Configuration (`sasrec_train_flat.yaml`)

Key configurations:
- `model`: Uses `src.models.modules.sasrec_module.SASRecModule`
- `loss_function`: CrossEntropyLoss for next item prediction
- `optimizer`: AdamW optimizer with default learning rate 0.001
- `scheduler`: StepLR learning rate scheduler
- `evaluator`: SequenceEvaluator with hit_rate@10, ndcg@10, recall@20 metrics

### SASRec Inference Configuration (`sasrec_inference_flat.yaml`)

Key configurations:
- `model`: Uses `src.modules.sasrec_inference_module.SASRecInferenceModule`
- `callbacks`: Uses `LocalPickleWriter` to save embeddings in the same format as LLM embeddings
- `model_input_map`: Maps input features to model input names

## Model Architecture

The SASRec implementation includes:

### SASRec Core Model (`src/models/components/network_blocks/sasrec.py`)
- Multi-head self-attention mechanism
- Transformer layers with feed-forward networks
- Item embeddings and position embeddings
- Layer normalization and dropout for regularization

### SASRec Module (`src/models/modules/sasrec_module.py`)
- LightningModule wrapper for training, validation, and testing
- Supports standard training loop with validation and test steps
- Includes metrics calculation for recommendation performance

### SASRec Inference Module (`src/modules/sasrec_inference_module.py`)
- Specialized module for generating item embeddings
- Can generate embeddings from item IDs directly or from sequences
- Outputs embeddings in the same format as the LLM-based semantic embedding module

## Customization

You can customize the SASRec model by modifying the YAML configuration parameters:

- `hidden_size`: Adjust the dimensionality of item embeddings
- `num_attention_heads`: Increase for more sophisticated attention mechanisms
- `num_hidden_layers`: Increase for more complex model capacity
- `hidden_dropout_prob` and `attention_probs_dropout_prob`: Adjust regularization
- `max_seq_length`: Adjust based on your average sequence length

## Integration with GRID Pipeline

The SASRec integration is designed to work seamlessly with the existing GRID pipeline:

1. **Embedding Generation**: SASRec generates embeddings in the same format as LLMs
2. **Semantic ID Learning**: Uses the same residual quantization (RQ-KMeans, RVQ, RQ-VAE) models
3. **Generative Recommendation**: Uses the same TIGER model for generative recommendation with SIDs

## Benefits of SASRec over LLM-based Embeddings

- **Sequential Awareness**: SASRec captures sequential patterns from user interactions
- **Efficiency**: Typically smaller and faster to train than large LLMs
- **Cold Start Handling**: Can learn meaningful embeddings even for items without rich text descriptions
- **Task-Specific**: Optimized specifically for recommendation tasks
- **Resource Efficiency**: Requires fewer computational resources compared to large language models

## Troubleshooting

1. **Vocabulary Size**: Ensure `item_vocab_size` matches the actual number of unique items in your dataset
2. **Sequence Length**: Adjust `max_seq_length` to match your average user interaction sequence length
3. **Memory Issues**: Reduce `batch_size_per_device` if you encounter out-of-memory errors
4. **Performance**: Increase model capacity (more layers, larger hidden size) if recommendation performance is poor

## Citation

If you use this SASRec implementation in your research, please cite the original SASRec paper:

```bibtex
@inproceedings{kang2018self,
  title={Self-attentive sequential recommendation},
  author={Kang, Wang-Cheng and McAuley, Julian},
  booktitle={2018 IEEE international conference on data mining (ICDM)},
  pages={197--206},
  year={2018},
  organization={IEEE}
}
```

And also cite the GRID paper:

```bibtex
@inproceedings{grid,
  title     = {Generative Recommendation with Semantic IDs: A Practitioner's Handbook},
  author    = {Ju, Clark Mingxuan and Collins, Liam and Neves, Leonardo and Kumar, Bhuvesh and Wang, Louis Yufeng and Zhao, Tong and Shah, Neil},
  booktitle = {Proceedings of the 34th ACM International Conference on Information and Knowledge Management (CIKM)},
  year      = {2025}
}
```

## Contact

For questions and support, please create an issue on the GRID GitHub repository or contact the development team.