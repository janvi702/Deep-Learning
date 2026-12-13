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
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 3. Define Generator and Discriminator architectures
class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_dim=28 * 28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, img_dim),
            nn.Tanh()  # matches [-1, 1] normalized image range
        )

    def forward(self, z):
        img = self.net(z)
        return img.view(-1, 1, 28, 28)

class Discriminator(nn.Module):
    def __init__(self, img_dim=28 * 28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)  # raw logit (real vs. fake)
        )

    def forward(self, x):
        return self.net(x)

latent_dim = 100
gen = Generator(latent_dim=latent_dim).to(device)
disc = Discriminator().to(device)

criterion = nn.BCEWithLogitsLoss()
opt_gen = optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_disc = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))

# 4. Adversarial training loop
epochs = 5
for epoch in range(epochs):
    gen.train()
    disc.train()
    d_loss_sum, g_loss_sum = 0.0, 0.0

    for real_imgs, _ in train_loader:
        real_imgs = real_imgs.to(device)
        batch_size = real_imgs.size(0)

        real_targets = torch.ones(batch_size, 1, device=device)
        fake_targets = torch.zeros(batch_size, 1, device=device)

        # --- Train Discriminator: maximize log(D(x)) + log(1 - D(G(z))) ---
        z = torch.randn(batch_size, latent_dim, device=device)
        fake_imgs = gen(z).detach()

        opt_disc.zero_grad()
        loss_real = criterion(disc(real_imgs), real_targets)
        loss_fake = criterion(disc(fake_imgs), fake_targets)
        d_loss = (loss_real + loss_fake) / 2
        d_loss.backward()
        opt_disc.step()

        # --- Train Generator: fool Discriminator into predicting real (1) ---
        z = torch.randn(batch_size, latent_dim, device=device)
        gen_imgs = gen(z)

        opt_gen.zero_grad()
        g_loss = criterion(disc(gen_imgs), real_targets)
        g_loss.backward()
        opt_gen.step()

        d_loss_sum += d_loss.item() * batch_size
        g_loss_sum += g_loss.item() * batch_size

    n_samples = len(train_dataset)
    print(
        f"Epoch {epoch + 1}/{epochs} - "
        f"D Loss: {d_loss_sum / n_samples:.4f}, G Loss: {g_loss_sum / n_samples:.4f}"
    )

# 5. Generate sample images from random noise
gen.eval()
with torch.no_grad():
    sample_noise = torch.randn(16, latent_dim, device=device)
    generated_samples = gen(sample_noise)

print("Generated batch shape:", generated_samples.shape)
