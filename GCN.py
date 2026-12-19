import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Build a synthetic graph (e.g., 12 nodes, 3 classes, 8-dim node features)
torch.manual_seed(42)
num_nodes = 12
in_features = 8
num_classes = 3

x = torch.randn(num_nodes, in_features, device=device)
labels = torch.randint(0, num_classes, (num_nodes,), device=device)

# Undirected edge list (pairs of connected node indices)
edges = [
    (0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5),
    (4, 6), (5, 7), (6, 7), (6, 8), (7, 9), (8, 10),
    (9, 11), (10, 11), (3, 4), (8, 9)
]

adj = torch.zeros((num_nodes, num_nodes), device=device)
for u, v in edges:
    adj[u, v] = 1.0
    adj[v, u] = 1.0

# Add self-loops (A_hat = A + I) and compute symmetric normalization D^(-1/2) A_hat D^(-1/2)
adj_hat = adj + torch.eye(num_nodes, device=device)
deg = adj_hat.sum(dim=1)
deg_inv_sqrt = torch.pow(deg, -0.5)
deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
norm_adj = torch.diag(deg_inv_sqrt) @ adj_hat @ torch.diag(deg_inv_sqrt)

# Simple train/test node masks
train_mask = torch.tensor([True] * 8 + [False] * 4, device=device)
test_mask = ~train_mask

# 3. Define GCN Layer and Model
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h, norm_adj_matrix):
        # Aggregate neighbor features, then apply linear projection
        agg = norm_adj_matrix @ h
        return self.linear(agg)

class NodeGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, h, norm_adj_matrix):
        h = F.relu(self.gc1(h, norm_adj_matrix))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.gc2(h, norm_adj_matrix)

model = NodeGCN(in_features, hidden_dim=16, num_classes=num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)

# 4. Train loop (full-batch transductive node classification)
epochs = 50
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    logits = model(x, norm_adj)
    loss = F.cross_entropy(logits[train_mask], labels[train_mask])
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1:02d}/{epochs} - Train Loss: {loss.item():.4f}")

# 5. Evaluate on test nodes
model.eval()
with torch.no_grad():
    logits = model(x, norm_adj)
    preds = logits[test_mask].argmax(dim=1)
    acc = (preds == labels[test_mask]).float().mean().item()

print(f"Test Node Accuracy: {100 * acc:.2f}%")
