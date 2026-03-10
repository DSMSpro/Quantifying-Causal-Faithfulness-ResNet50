import torch
import torch.nn as nn


ce_criterion = nn.CrossEntropyLoss()
mse_criterion = nn.MSELoss()


def integrity_loss(logits, labels, recon, images, lambda_recon=0.05):
    """
    Stable Integrity Loss

    Total Loss = CE + lambda * MSE
    """

    ce_loss = ce_criterion(logits, labels)

    # Clamp reconstruction output for stability
    recon = torch.clamp(recon, 0, 1)

    recon_loss = mse_criterion(recon, images)

    total_loss = ce_loss + lambda_recon * recon_loss

    return total_loss, ce_loss, recon_loss