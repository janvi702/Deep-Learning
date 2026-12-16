import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load FashionMNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # pixel values in [-1, 1]
])

train_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# 3. Define U-Net building blocks and architecture
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class FashionUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        # Encoder (contracting path)
        self.enc1 = DoubleConv(in_channels, 32)       # 28x28 -> 32 ch
        self.pool1 = nn.MaxPool2d(2, 2)               # 28x28 -> 14x14

        self.enc2 = DoubleConv(32, 64)                # 14x14 -> 64 ch
        self.pool2 = nn.MaxPool2d(2, 2)               # 14x14 -> 7x7

        # Bottleneck
        self.bottleneck = DoubleConv(64, 128)         # 7x7 -> 128 ch

        # Decoder (expansive path with skip connections)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)  # 7x7 -> 14x14
        self.dec2 = DoubleConv(64 + 64, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)   # 14x14 -> 28x28
        self.dec1 = DoubleConv(32 + 32, 32)

        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.tanh(self.out_conv(d1))

model = FashionUNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

noise_std = 0.3

# 4. Train loop (reconstruct clean images from noisy inputs)
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for clean_imgs, _ in train_loader:
        clean_imgs = clean_imgs.to(device)
        noisy_imgs = torch.clamp(clean_imgs + noise_std * torch.randn_like(clean_imgs), -1.0, 1.0)

        optimizer.zero_grad()
        denoised = model(noisy_imgs)
        loss = criterion(denoised, clean_imgs)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * clean_imgs.size(0)

    print(f"Epoch {epoch + 1}/{epochs} - Denoise MSE Loss: {running_loss / len(train_dataset):.4f}")

# 5. Evaluate denoising MSE on test set
model.eval()
test_loss = 0.0
with torch.no_grad():
    for clean_imgs, _ in test_loader:
        clean_imgs = clean_imgs.to(device)
        noisy_imgs = torch.clamp(clean_imgs + noise_std * torch.randn_like(clean_imgs), -1.0, 1.0)
        denoised = model(noisy_imgs)
        test_loss += criterion(denoised, clean_imgs).item() * clean_imgs.size(0)

print(f"Test Denoising MSE: {test_loss / len(test_dataset):.4f}")
