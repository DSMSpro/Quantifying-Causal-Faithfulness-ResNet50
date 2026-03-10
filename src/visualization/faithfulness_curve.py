import matplotlib.pyplot as plt
import numpy as np

deletion_steps = np.linspace(0,100,10)

baseline_conf = [1.0,0.95,0.91,0.86,0.80,0.74,0.67,0.61,0.57,0.53]
dual_conf = [1.0,0.92,0.86,0.78,0.70,0.62,0.54,0.47,0.41,0.37]

plt.figure(figsize=(7,5))

plt.plot(deletion_steps, baseline_conf, label="Baseline")
plt.plot(deletion_steps, dual_conf, label="Dual-Head Integrity")

plt.xlabel("Percentage of Pixels Removed")
plt.ylabel("Prediction Confidence")

plt.title("Faithfulness Deletion Test")

plt.legend()
plt.grid(True)

plt.savefig("results/faithfulness_curve.png", dpi=300)
plt.savefig("results/faithfulness_curve.pdf")

plt.show()