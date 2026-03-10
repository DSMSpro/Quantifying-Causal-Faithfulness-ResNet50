import torch
import numpy as np
from tqdm import tqdm
from src.xai.attribution_engine import AttributionEngine


def delete_top_pixels(image, attribution, fraction=0.1):

    img = image.clone()

    attr = attribution.flatten()
    k = int(len(attr) * fraction)

    indices = np.argsort(-attr)[:k]

    img_flat = img.view(-1)

    img_flat[indices] = 0.0

    return img


def evaluate_faithfulness(model, loader, device, subset_size=500):

    engine = AttributionEngine(model, device)

    drops = []

    count = 0

    for images, labels in tqdm(loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        probs = torch.softmax(outputs, dim=1)

        _, preds = torch.max(probs, 1)

        for i in range(images.size(0)):

            if count >= subset_size:
                break

            img = images[i:i+1]

            # Original confidence
            original_conf = probs[i, preds[i]].item()

            # Attribution
            ig_attr, _ = engine.compute_attributions(img, preds[i])

            attr = engine.normalize(ig_attr)

            # Delete top pixels
            modified_img = delete_top_pixels(img, attr)

            outputs_mod = model(modified_img)

            if isinstance(outputs_mod, tuple):
                outputs_mod = outputs_mod[0]

            probs_mod = torch.softmax(outputs_mod, dim=1)

            new_conf = probs_mod[0, preds[i]].item()

            drop = original_conf - new_conf

            drops.append(drop)

            count += 1

        if count >= subset_size:
            break

    return np.mean(drops)