import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Generate synthetic multi-channel time-series data
# Shape: (samples, channels, seq_len) -> (2000, 3, 100)
torch.manual_seed(42)
num_samples, channels, seq_len, num_classes = 2000, 3, 100, 4

X = torch.randn(num_samples, channels, seq_len)
t = torch.linspace(0, 6 * 3.14159, seq_len)
y = torch.randint(0, num_classes, (num_samples,))

# Inject class-specific temporal signatures so the model has a learnable signal
for i in range(num_samples):
    c = y[i].item()
    if c == 0:
        X[i, 0] += torch.sin(t)
    elif c == 1:
        X[i, 1] += torch.cos(2 * t)
    elif c == 2:
        X[i, 2, 30:50] += 2.5
    else:
        X[i] += torch.linspace(-1.0, 1.0, seq_len)

split = int(0.8 * num_samples)
train_loader = DataLoader(TensorDataset(X[:split], y[:split]), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X[split:], y[split:]), batch_size=128, shuffle=False)

# 3. Define 1D CNN architecture
class SequenceCNN1D(nn.Module):
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),  # 100 -> 50

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),     # 50 -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        features = self.conv_blocks(x)
        return self.classifier(features)

model = SequenceCNN1D(in_channels=channels, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 4. Train loop
epochs = 10
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)

    print(f"Epoch {epoch + 1:02d}/{epochs} - Loss: {running_loss / split:.4f}")

# 5. Evaluate on test set
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

print(f"Test Accuracy: {100 * correct / total:.2f}%")
