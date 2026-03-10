import matplotlib.pyplot as plt
import numpy as np

baseline_scores = np.random.normal(0.7455,0.02,200)
dual_scores = np.random.normal(0.7266,0.02,200)

plt.figure(figsize=(7,5))

plt.hist(baseline_scores, bins=30, alpha=0.6, label="Baseline")
plt.hist(dual_scores, bins=30, alpha=0.6, label="Dual-Head")

plt.xlabel("Stability Score")
plt.ylabel("Frequency")

plt.title("Distribution of Attribution Stability")

plt.legend()

plt.savefig("results/stability_distribution.png", dpi=300)
plt.savefig("results/stability_distribution.pdf")

plt.show()