import matplotlib.pyplot as plt

models = ["Baseline", "Dual-Head"]

eis_scores = [0.648,0.670]

plt.figure(figsize=(6,4))

plt.bar(models,eis_scores)

plt.ylabel("Explainable Integrity Score (EIS)")
plt.title("Integrity Score Comparison")

plt.ylim(0.6,0.7)

plt.grid(axis="y")

plt.savefig("results/eis_comparison.png", dpi=300)
plt.savefig("results/eis_comparison.pdf")

plt.show()