import torch
import os
from typing import Dict, List, Optional
import tensorflow as tf  # For reading TFRecord files


def get_item_vocab_size(data_dir: str) -> int:
    """
    Calculate the number of unique items in the dataset by scanning all TFRecord files.

    Args:
        data_dir: Root directory containing train/validation/test items directories

    Returns:
        item_vocab_size: Number of unique items in the dataset
    """
    unique_items = set()

    # Check all directories that might contain sequence data
    directories_to_check = ['train', 'validation', 'test', 'items']

    for dir_name in directories_to_check:
        dir_path = os.path.join(data_dir, dir_name)
        if not os.path.exists(dir_path):
            continue

        # Get all TFRecord files in the directory
        for filename in os.listdir(dir_path):
            if not filename.endswith('.tfrecord'):
                continue

            file_path = os.path.join(dir_path, filename)
            print(f"Scanning file: {file_path}")

            # Read and parse TFRecord file
            try:
                raw_dataset = tf.data.TFRecordDataset(file_path)

                for raw_record in raw_dataset:
                    try:
                        # Parse the record (schema might vary)
                        example = tf.train.Example()
                        example.ParseFromString(raw_record.numpy())

                        # Extract item IDs from different possible fields
                        if 'input_ids' in example.features.feature:
                            input_ids = example.features.feature['input_ids'].int64_list.value
                            unique_items.update(input_ids)
                        elif 'id' in example.features.feature:
                            item_id = example.features.feature['id'].int64_list.value
                            unique_items.update(item_id)
                        elif 'item_ids' in example.features.feature:
                            item_ids = example.features.feature['item_ids'].int64_list.value
                            unique_items.update(item_ids)
                        elif 'sequence' in example.features.feature:
                            sequence = example.features.feature['sequence'].int64_list.value
                            unique_items.update(sequence)
                    except Exception as e:
                        print(f"Error parsing record: {e}")
                        continue

            except Exception as e:
                print(f"Error reading file {file_path}: {e}")
                continue

    item_vocab_size = len(unique_items)
    print(f"Found {item_vocab_size} unique items")

    # If no items found, return a default value
    if item_vocab_size == 0:
        print("Warning: No items found in dataset. Using default vocab size of 10000")
        item_vocab_size = 10000

    return item_vocab_size


def create_dummy_dataset(data_dir: str, num_items: int = 1000, num_samples: int = 10000) -> None:
    """
    Create a dummy dataset for testing purposes.

    Args:
        data_dir: Directory to create the dummy dataset in
        num_items: Number of unique items to create
        num_samples: Number of samples to create
    """
    # Create directories
    directories = ['train', 'validation', 'test', 'items']
    for dir_name in directories:
        dir_path = os.path.join(data_dir, dir_name)
        os.makedirs(dir_path, exist_ok=True)

    # Create dummy items
    items_dir = os.path.join(data_dir, 'items')
    writer = tf.io.TFRecordWriter(os.path.join(items_dir, 'items.tfrecord'))

    for item_id in range(1, num_items + 1):
        example = tf.train.Example(features=tf.train.Features(feature={
            'id': tf.train.Feature(int64_list=tf.train.Int64List(value=[item_id])),
            'text': tf.train.Feature(bytes_list=tf.train.BytesList(value=[f'Dummy item {item_id}'.encode()])),
        }))
        writer.write(example.SerializeToString())
    writer.close()

    # Create dummy sequences
    for split, num_split_samples in zip(['train', 'validation', 'test'], [8000, 1000, 1000]):
        split_dir = os.path.join(data_dir, split)
        writer = tf.io.TFRecordWriter(os.path.join(split_dir, f'{split}.tfrecord'))

        for i in range(num_split_samples):
            # Create a random sequence
            seq_length = torch.randint(5, 50, (1,)).item()
            sequence = torch.randint(1, num_items + 1, (seq_length,)).tolist()

            # Create input_ids (all except last) and labels (last item)
            input_ids = sequence[:-1]
            labels = [sequence[-1]]

            example = tf.train.Example(features=tf.train.Features(feature={
                'input_ids': tf.train.Feature(int64_list=tf.train.Int64List(value=input_ids)),
                'labels': tf.train.Feature(int64_list=tf.train.Int64List(value=labels)),
                'attention_mask': tf.train.Feature(int64_list=tf.train.Int64List(value=[1]*len(input_ids))),
            }))
            writer.write(example.SerializeToString())
        writer.close()

    print(f"Created dummy dataset with {num_items} items and {num_samples} samples in {data_dir}")


if __name__ == "__main__":
    # Example usage
    import argparse
    parser = argparse.ArgumentParser(description='Dataset utility functions')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset directory')
    parser.add_argument('--action', type=str, choices=['count', 'create_dummy'], required=True,
                        help='Action to perform: count unique items or create dummy dataset')
    parser.add_argument('--num_items', type=int, default=1000, help='Number of items for dummy dataset')
    parser.add_argument('--num_samples', type=int, default=10000, help='Number of samples for dummy dataset')

    args = parser.parse_args()

    if args.action == 'count':
        vocab_size = get_item_vocab_size(args.data_dir)
        print(f"Item vocabulary size: {vocab_size}")
    elif args.action == 'create_dummy':
        create_dummy_dataset(args.data_dir, args.num_items, args.num_samples)