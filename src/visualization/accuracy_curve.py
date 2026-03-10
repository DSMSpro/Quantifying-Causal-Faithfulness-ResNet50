import matplotlib.pyplot as plt

epochs = list(range(1,26))

# Example training logs (replace if you saved actual logs)
train_acc = [
10,18,28,36,45,53,60,65,70,74,
78,81,84,86,88,89,90,91,92,93,
93.5,94,94.2,94.4,94.49
]

val_acc = [
10,20,30,38,47,55,62,67,72,76,
80,83,85,87,88,89,89.5,90,90.1,90.2,
90.25,90.3,90.32,90.35,90.37
]

plt.figure(figsize=(7,5))

plt.plot(epochs, train_acc, label="Training Accuracy")
plt.plot(epochs, val_acc, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Model Training Convergence")
plt.legend()
plt.grid(True)

plt.savefig("results/accuracy_curve.png", dpi=300)
plt.savefig("results/accuracy_curve.pdf")

plt.show()