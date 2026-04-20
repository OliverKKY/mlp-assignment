import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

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
INPUT_SIZE = 28 * 28
HIDDEN_SIZE = 1
NUM_CLASSES = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 10

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)

train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST("./data", train=False, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.layer_1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        # self.layer_3 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.output_layer = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.layer_1(x))
        # x = self.relu(self.layer_2(x))
        x = self.output_layer(x)
        return x


model = SimpleMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

for epoch in range(EPOCHS):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

    # Evaluate with sklearn's accuracy_score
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
    print(f"Epoch {epoch + 1}/{EPOCHS}, Test Accuracy: {acc:.2f}%")


def visualize_predictions(model, test_dataset, device, num_samples=10):
    model.eval()
    fig, axs = plt.subplots(1, num_samples, figsize=(15, 1.5))

    for i in range(num_samples):
        image, label = test_dataset[i * 100]
        with torch.no_grad():
            output = model(image.unsqueeze(0).to(device))
            prediction = torch.argmax(output, dim=1).item()

        axs[i].imshow(image.cpu().squeeze(), cmap="gray")
        axs[i].set_title(f"P: {prediction} ({label})", fontsize=10)
        axs[i].axis("off")

    plt.tight_layout()
    plt.show()


visualize_predictions(model, test_dataset, device)
