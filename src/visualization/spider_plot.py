import matplotlib.pyplot as plt
import numpy as np

# Metrics
metrics = ["Accuracy", "Consensus", "Stability", "Faithfulness", "EIS"]

# Results
baseline = [90.18, 0.1380, 0.7455, 0.5736, 0.648]
dualhead = [90.37, 0.1469, 0.7266, 0.6217, 0.670]

# Normalize accuracy for radar plot
baseline[0] = baseline[0] / 100
dualhead[0] = dualhead[0] / 100

# Angles
angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False)
angles = np.concatenate((angles, [angles[0]]))

baseline = np.concatenate((baseline, [baseline[0]]))
dualhead = np.concatenate((dualhead, [dualhead[0]]))

# Create figure
fig = plt.figure(figsize=(7,7))
ax = fig.add_subplot(111, polar=True)

# Plot baseline
ax.plot(angles, baseline, linewidth=2, label="Baseline")
ax.fill(angles, baseline, alpha=0.1)

# Plot dual-head
ax.plot(angles, dualhead, linewidth=2, label="Dual-Head Integrity")
ax.fill(angles, dualhead, alpha=0.1)

# Labels
ax.set_thetagrids(angles[:-1] * 180/np.pi, metrics)

# Grid
ax.grid(True)

# Title
plt.title("Explainability Performance Comparison", fontsize=14)

# Legend
plt.legend(loc="upper right")

# Save high resolution
plt.savefig("results/spider_plot.png", dpi=300)

# Save vector format (best for papers)
plt.savefig("results/spider_plot.pdf")

plt.show()