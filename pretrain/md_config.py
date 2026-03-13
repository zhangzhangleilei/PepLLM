import argparse


def get_finetune_config2():
    parser = argparse.ArgumentParser(description="Fine-tuning configuration for PepLLM")
    
    parser.add_argument('--data_url', type=str, default="", help="Path to training data file")
    parser.add_argument('--save_url_checkpoint', type=str, default="", help="Directory to save checkpoints")
    parser.add_argument('--save_url', type=str, default="", help="Directory to save final model")
    parser.add_argument('--batch_size', type=int, default=512, help="Batch size for training")
    parser.add_argument('--epochs', type=int, default=1, help="Number of training epochs")
    parser.add_argument('--resume', action='store_true', help="Resume training from latest checkpoint")
    parser.add_argument('--chunk_size', type=int, default=1000000, help="Chunk size for data loading")

    finetune_args = parser.parse_args()
    return finetune_args


args = get_finetune_config2()


class Config:
    def __init__(self):
        # Transformer Architecture
        self.d_model = 4096
        self.n_heads = 16
        self.num_layers = 16
        self.intermediate_size = 2048
        self.dropout = 0.2

        # Relative Position Bias
        self.num_buckets = 32
        self.max_distance = 128

        # Dataset & Embedding
        self.vocab_size = 28
        self.prop_dim = 1024
        self.maxlen = 64
        self.maskprob = 0.1
        self.max_len_phy = 1024

        # Training
        self.batch_size = args.batch_size
        self.learning_rate = 1e-07
        self.num_epochs = args.epochs