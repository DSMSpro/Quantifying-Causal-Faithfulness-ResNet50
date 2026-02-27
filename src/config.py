import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 128          # GPU enabled
EPOCHS = 60
LEARNING_RATE = 0.001
LAMBDA_RECON = 0.3
NUM_CLASSES = 10
NUM_WORKERS = 4