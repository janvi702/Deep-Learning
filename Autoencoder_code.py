import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load FashionMNIST dataset (unsupervised reconstruction uses input images as targets)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # pixel values in [-1, 1]
])

train_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# 3. Define Encoder-Decoder Autoencoder architecture
class FashionAutoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        # Encoder: (batch, 1, 28, 28) -> (batch, latent_dim)
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 14x14 -> 7x7
            nn.ReLU(),
            nn.Flatten()                                           # -> 32 * 7 * 7 = 1568
        )
        self.fc_encode = nn.Linear(32 * 7 * 7, latent_dim)

        # Decoder: (batch, latent_dim) -> (batch, 1, 28, 28)
        self.fc_decode = nn.Linear(latent_dim, 32 * 7 * 7)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1), # 7x7 -> 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # 14x14 -> 28x28
            nn.Tanh()  # matches [-1, 1] normalized input range
        )

    def forward(self, x):
        z = self.fc_encode(self.encoder_conv(x))
        h = self.fc_decode(z).view(-1, 32, 7, 7)
        reconstructed = self.decoder_conv(h)
        return reconstructed, z

model = FashionAutoencoder(latent_dim=16).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 4. Train loop (reconstruct input images without using class labels)
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, _ in train_loader:
        images = images.to(device)

        optimizer.zero_grad()
        reconstructed, _ = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    print(f"Epoch {epoch + 1}/{epochs} - Recon MSE Loss: {running_loss / len(train_dataset):.4f}")

# 5. Evaluate reconstruction error on test set
model.eval()
test_loss = 0.0
with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)
        reconstructed, _ = model(images)
        test_loss += criterion(reconstructed, images).item() * images.size(0)

print(f"Test Reconstruction MSE: {test_loss / len(test_dataset):.4f}")
