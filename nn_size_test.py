import os
import time

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# --- 1. Environment Setup ---
# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def select_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")

    try:
        test_layer = nn.Linear(4, 2).to("cuda")
        test_input = torch.randn(1, 4, device="cuda")
        _ = test_layer(test_input)
        return torch.device("cuda")
    except Exception as exc:
        print(f"CUDA unavailable for this PyTorch build, falling back to CPU: {exc}")
        return torch.device("cpu")


device = select_device()
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"Number of GPUs: {torch.cuda.device_count()}")

# --- 2. Constants and Data ---
INPUT_SIZE = 28 * 28
NUM_CLASSES = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 5  # Kept at 5 for speed, increase to 10 or 20 for final paper

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)

print("Loading datasets...")
train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST("./data", train=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# --- 3. Model Definition ---
class FlexibleMLP(nn.Module):
    def __init__(self, hidden_layers):
        super(FlexibleMLP, self).__init__()
        layers = []
        input_dim = INPUT_SIZE

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, NUM_CLASSES))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.model(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- 4. Training Function ---
def train_and_evaluate(hidden_layers):
    """
    Returns: acc, model, param_count, preds, targets
    """
    model = FlexibleMLP(hidden_layers)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    param_count = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    # Training loop
    for epoch in range(EPOCHS):
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    # Evaluation loop
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            output = model(data)
            preds = torch.argmax(output, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(target.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = accuracy_score(all_targets, all_preds) * 100.0

    return acc, model, param_count, all_preds, all_targets


# --- 5. Experiment Loop ---
depths = [1, 2, 3, 4]
widths = [1, 2, 3, 4, 8, 16, 32, 512]

# Matrices to store results
acc_matrix = np.zeros((len(depths), len(widths)))
time_matrix = np.zeros((len(depths), len(widths)))  # New matrix for time
stats_list = []

best_acc = 0.0
best_model_data = None

print(f"Testing {len(depths) * len(widths)} configurations...")
print("-" * 60)

total_start_time = time.time()

for i, depth in enumerate(depths):
    for j, width in enumerate(widths):
        config = [width] * depth
        print(f"Testing config: Depth={depth}, Width={width}...", end=" ")

        # Measure time for specific config
        t_start = time.time()
        acc, model, params, preds, targets = train_and_evaluate(config)
        t_end = time.time()
        duration = t_end - t_start

        # Store results
        acc_matrix[i, j] = acc
        time_matrix[i, j] = duration

        print(f"Acc: {acc:.2f}%, Time: {duration:.2f}s")

        stats_list.append(
            {
                "Depth": depth,
                "Width": width,
                "Accuracy": acc,
                "Parameters": params,
                "Time": duration,
            }
        )

        if acc > best_acc:
            best_acc = acc
            best_model_data = (preds, targets, config)

total_duration = time.time() - total_start_time
print("-" * 60)
print(f"Experiment complete in {total_duration:.1f} seconds.")

# --- 6. Visualization ---

# 1. Heatmap: Accuracy vs Architecture
plt.figure(figsize=(10, 8))
sns.heatmap(
    acc_matrix,
    annot=True,
    fmt=".1f",
    cmap="viridis",
    xticklabels=widths,
    yticklabels=depths,
    cbar_kws={"label": "Accuracy (%)"},
)
plt.xlabel("Neurons per Layer (Width)")
plt.ylabel("Number of Layers (Depth)")
plt.title("Accuracy vs. Network Architecture")
plt.tight_layout()
plt.savefig("1_heatmap_accuracy.png")
print("Saved: 1_heatmap_accuracy.png")

# 2. Heatmap: Time vs Architecture (NEW)
plt.figure(figsize=(10, 8))
sns.heatmap(
    time_matrix,
    annot=True,
    fmt=".2f",
    cmap="Reds",
    xticklabels=widths,
    yticklabels=depths,
    cbar_kws={"label": "Training Time (s)"},
)
plt.xlabel("Neurons per Layer (Width)")
plt.ylabel("Number of Layers (Depth)")
plt.title("Training Time vs. Network Architecture")
plt.tight_layout()
plt.savefig("2_heatmap_time.png")
print("Saved: 2_heatmap_time.png")

# 3. Scatter Plot: Params vs Accuracy
df = pd.DataFrame(stats_list)
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="Parameters",
    y="Accuracy",
    hue="Depth",
    palette="deep",
    s=100,
    style="Depth",
)
plt.xscale("log")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.title("Model Capacity (Parameters) vs. Accuracy")
plt.xlabel("Number of Parameters (Log Scale)")
plt.ylabel("Test Accuracy (%)")
plt.tight_layout()
plt.savefig("3_params_vs_accuracy.png")
print("Saved: 3_params_vs_accuracy.png")

# 4. Confusion Matrix for Best Model
best_preds, best_targets, best_config = best_model_data
cm = confusion_matrix(best_targets, best_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title(
    f"Confusion Matrix (Best: D={len(best_config)}, W={best_config[0]}, Acc={best_acc:.2f}%)"
)
plt.tight_layout()
plt.savefig("4_best_model_confusion_matrix.png")
print("Saved: 4_best_model_confusion_matrix.png")

# 5. Smallest Model Viz
print("\nRetraining smallest model for visualization...")
min_w, min_d = widths[0], depths[0]
# Note: We don't care about return values here except the model
_, small_model, _, _, _ = train_and_evaluate([min_w] * min_d)


def visualize_predictions(model, test_dataset, device, filename):
    model.eval()
    indices = np.linspace(0, len(test_dataset) - 1, 10, dtype=int)

    fig, axs = plt.subplots(1, 10, figsize=(15, 2))
    for i, idx in enumerate(indices):
        image, label = test_dataset[idx]
        with torch.no_grad():
            output = model(image.unsqueeze(0).to(device))
            prediction = torch.argmax(output, dim=1).item()

        axs[i].imshow(image.squeeze(), cmap="gray")
        color = "green" if prediction == label else "red"
        axs[i].set_title(f"P:{prediction}\nT:{label}", color=color, fontsize=12)
        axs[i].axis("off")

    plt.suptitle(
        f"Smallest Model Predictions (Depth={min_d}, Width={min_w})", fontsize=14
    )
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved: {filename}")


visualize_predictions(small_model, test_dataset, device, "5_smallest_model_viz.png")

print("\nAll done.")
# plt.show()
