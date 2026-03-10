import torch

import src.config as config
from src.models.baseline_resnet18 import BaselineResNet18
from src.models.dual_head_resnet18 import DualHeadResNet18
from src.utils.dataloader import get_dataloaders
from src.xai.faithfulness_metric import evaluate_faithfulness


def load_model(model_class, checkpoint_path):

    model = model_class(num_classes=config.NUM_CLASSES).to(config.DEVICE)

    model.load_state_dict(torch.load(checkpoint_path))

    model.eval()

    return model


if __name__ == "__main__":

    _, test_loader = get_dataloaders()

    print("Evaluating Faithfulness for Baseline Model...")

    baseline_model = load_model(
        BaselineResNet18,
        "results/checkpoints/baseline_model_best.pth"
    )

    baseline_faithfulness = evaluate_faithfulness(
        baseline_model,
        test_loader,
        config.DEVICE
    )

    print("Evaluating Faithfulness for Dual-Head Model...")

    dual_model = load_model(
        DualHeadResNet18,
        "results/checkpoints/integrity_model_best.pth"
    )

    dual_faithfulness = evaluate_faithfulness(
        dual_model,
        test_loader,
        config.DEVICE
    )

    print("\n=== Faithfulness Score ===")
    print(f"Baseline: {baseline_faithfulness:.4f}")
    print(f"Dual-Head: {dual_faithfulness:.4f}")