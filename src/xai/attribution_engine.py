import torch
import numpy as np
from captum.attr import IntegratedGradients, GuidedBackprop


class AttributionEngine:

    def __init__(self, model, device):

        self.model = model
        self.model.eval()
        self.device = device

        # Wrapper so Captum only sees logits
        class ModelWrapper(torch.nn.Module):

            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):

                outputs = self.model(x)

                # Dual-head models return (logits, reconstruction)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                return outputs

        self.wrapper = ModelWrapper(self.model)

        self.ig = IntegratedGradients(self.wrapper)
        self.gbp = GuidedBackprop(self.wrapper)

    def compute_attributions(self, inputs, target):

        # Ensure leaf tensor for gradients
        inputs = inputs.to(self.device).detach().requires_grad_(True)

        # Integrated Gradients
        ig_attr = self.ig.attribute(
            inputs,
            target=target,
            n_steps=20
        )

        # Guided Backprop
        gbp_attr = self.gbp.attribute(
            inputs,
            target=target
        )

        return ig_attr.detach(), gbp_attr.detach()

    @staticmethod
    def normalize(attr):

        attr = attr.cpu().numpy()

        attr = np.abs(attr)

        attr = attr / (np.max(attr) + 1e-8)

        return attr

    @staticmethod
    def correlation(attr1, attr2):

        a1 = attr1.flatten()
        a2 = attr2.flatten()

        return np.corrcoef(a1, a2)[0, 1]