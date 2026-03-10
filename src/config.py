import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 0.0001
LAMBDA_RECON = 0.05
NUM_CLASSES = 10
NUM_WORKERS = 2