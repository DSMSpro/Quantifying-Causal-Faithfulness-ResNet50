import torch
import numpy as np
from tqdm import tqdm

import src.config as config
from src.models.dual_head_resnet18 import DualHeadResNet18
from src.models.baseline_resnet18 import BaselineResNet18
from src.utils.dataloader import get_dataloaders
from src.xai.attribution_engine import AttributionEngine


def load_model(model_class, checkpoint_path):
    model = model_class(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    return model


def evaluate_model(model, loader, subset_size=500):

    engine = AttributionEngine(model, config.DEVICE)

    correlations = []

    count = 0

    for images, labels in tqdm(loader):

        images = images.to(config.DEVICE)
        labels = labels.to(config.DEVICE)

        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        _, preds = torch.max(outputs, 1)

        for i in range(images.size(0)):

            if count >= subset_size:
                break

            ig_attr, gbp_attr = engine.compute_attributions(
                images[i:i+1],
                preds[i]
            )

            ig_norm = engine.normalize(ig_attr)
            gbp_norm = engine.normalize(gbp_attr)

            corr = engine.correlation(ig_norm, gbp_norm)
            correlations.append(corr)

            count += 1

        if count >= subset_size:
            break

    return np.mean(correlations)


if __name__ == "__main__":

    _, test_loader = get_dataloaders()

    print("Evaluating Baseline Model...")
    baseline_model = load_model(
        BaselineResNet18,
        "results/checkpoints/baseline_model_best.pth"
    )
    baseline_corr = evaluate_model(baseline_model, test_loader)

    print("Evaluating Dual-Head Model...")
    dual_model = load_model(
        DualHeadResNet18,
        "results/checkpoints/integrity_model_best.pth"
    )
    dual_corr = evaluate_model(dual_model, test_loader)

    print("\n=== Attribution Correlation (IG vs GBP) ===")
    print(f"Baseline: {baseline_corr:.4f}")
    print(f"Dual-Head: {dual_corr:.4f}")