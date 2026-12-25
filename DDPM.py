import torch
import torch.nn as nn
import torch.nn.functional as F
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
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

# 3. Cosine/linear diffusion schedule precomputations
T = 200
betas = torch.linspace(1e-4, 2e-2, T, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def q_sample(x0, t, noise):
    """Forward diffusion: sample x_t ~ q(x_t | x_0)."""
    a = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    b = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return a * x0 + b * noise

# 4. Time-conditioned noise-prediction network
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        t_norm = (t.float() / T).unsqueeze(-1)
        return self.net(t_norm)

class SimpleNoisePredictor(nn.Module):
    def __init__(self, channels=1, base_ch=64, time_dim=128):
        super().__init__()
        self.time_mlp = TimeEmbedding(time_dim)
        self.t_proj1 = nn.Linear(time_dim, base_ch)
        self.t_proj2 = nn.Linear(time_dim, base_ch * 2)

        self.enc1 = nn.Sequential(
            nn.Conv2d(channels, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
        )
        self.pool = nn.MaxPool2d(2)  # 28x28 -> 14x14

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
        )
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec = nn.Sequential(
            nn.Conv2d(base_ch * 3, base_ch, 3, padding=1),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, channels, 3, padding=1),
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        h1 = self.enc1(x)
        h1 = h1 + self.t_proj1(t_emb).view(x.size(0), -1, 1, 1)

        h2 = self.enc2(self.pool(h1))
        h2 = h2 + self.t_proj2(t_emb).view(x.size(0), -1, 1, 1)

        h_up = self.up(h2)
        out = self.dec(torch.cat([h_up, h1], dim=1))
        return out

model = SimpleNoisePredictor().to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# 5. Train loop (predict added noise epsilon at random timestep t)
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for x0, _ in train_loader:
        x0 = x0.to(device)
        batch_size = x0.size(0)
        t = torch.randint(0, T, (batch_size,), device=device)
        noise = torch.randn_like(x0)

        xt = q_sample(x0, t, noise)
        pred_noise = model(xt, t)
        loss = F.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_size

    print(f"Epoch {epoch + 1}/{epochs} - Noise MSE Loss: {running_loss / len(train_dataset):.4f}")

# 6. Reverse diffusion sampling (generate images from pure noise)
model.eval()
with torch.no_grad():
    x = torch.randn(16, 1, 28, 28, device=device)
    for step in reversed(range(T)):
        t_batch = torch.full((x.size(0),), step, device=device, dtype=torch.long)
        pred_noise = model(x, t_batch)

        alpha = alphas[step]
        alpha_bar = alphas_cumprod[step]
        beta = betas[step]

        mean = (1.0 / torch.sqrt(alpha)) * (
            x - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * pred_noise
        )
        if step > 0:
            x = mean + torch.sqrt(beta) * torch.randn_like(x)
        else:
            x = mean

print("Generated diffusion samples shape:", x.shape)
