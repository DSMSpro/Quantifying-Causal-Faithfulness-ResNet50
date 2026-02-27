Project Title:
A Dual-Head ResNet-50 Framework with Consensus XAI and Harmonic Score Transformation

Project Overview:
This project proposes a Self-Supervised Integrity Framework for auditing decision reliability in deep convolutional neural networks. The system extends a modified ResNet-50 backbone with a dual-head architecture that simultaneously performs classification and input reconstruction to enforce latent manifold consistency.

To quantify explanation reliability, a Consensus XAI Engine integrates Smoothed Integrated Gradients and Guided Backpropagation, followed by a mathematically grounded Harmonic Explainable Integrity Score (EIS).

The framework transforms explainability from qualitative visualization into quantitative integrity verification.

Abstract:
Deep convolutional neural networks often achieve high accuracy while relying on spurious or non-causal features, leading to the Plausibility Illusion. This work introduces a dual-head modified ResNet-50 architecture trained on CIFAR-10, where a reconstruction branch enforces manifold consistency and reduces shortcut learning. A consensus attribution framework aggregates Smoothed Integrated Gradients and Guided Backpropagation to improve explanation stability. A beta-weighted Harmonic Explainable Integrity Score (EIS) quantitatively evaluates attribution faithfulness and penalizes unstable reasoning. Experimental results demonstrate improved causal alignment and robustness compared to baseline models, enabling real-time integrity auditing for safety-critical AI systems.

System Architecture:
The framework follows a Predict–Reconstruct–Audit–Score pipeline:
    1.CIFAR-10 input image (32×32)
    2.Modified ResNet-50 encoder (3×3 stride-1, no maxpool)
    3.Dual heads:
        i.Classification logits
        ii.Reconstructed image
    4.Attribution maps via:
        i.Smoothed Integrated Gradients
        ii.Guided Backpropagation
    5.Consensus heatmap aggregation
    6.Stability & Faithfulness computation
    7.Harmonic EIS calculation
    8.Output:
        i.Predicted class
        ii.Attribution visualization
        iii.Quantitative integrity certificate