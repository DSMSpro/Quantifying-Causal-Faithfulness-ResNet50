import torch
import numpy as np
from tqdm import tqdm
from src.xai.attribution_engine import AttributionEngine


def add_noise(image, noise_std=0.02):
    noise = torch.randn_like(image) * noise_std
    noisy_image = image + noise
    noisy_image = torch.clamp(noisy_image, 0, 1)
    return noisy_image


def attribution_similarity(attr1, attr2):

    a1 = attr1.flatten()
    a2 = attr2.flatten()

    return np.corrcoef(a1, a2)[0, 1]


def evaluate_stability(model, loader, device, subset_size=500):

    engine = AttributionEngine(model, device)

    similarities = []
    count = 0

    for images, labels in tqdm(loader):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        _, preds = torch.max(outputs, 1)

        for i in range(images.size(0)):

            if count >= subset_size:
                break

            img = images[i:i+1]

            # Original attribution
            ig_attr, _ = engine.compute_attributions(img, preds[i])
            ig_norm = engine.normalize(ig_attr)

            # Noisy image
            noisy_img = add_noise(img)

            ig_attr_noisy, _ = engine.compute_attributions(noisy_img, preds[i])
            ig_norm_noisy = engine.normalize(ig_attr_noisy)

            sim = attribution_similarity(ig_norm, ig_norm_noisy)

            similarities.append(sim)

            count += 1

        if count >= subset_size:
            break

    return np.mean(similarities)