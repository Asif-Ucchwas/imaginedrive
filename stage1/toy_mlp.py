import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"


class SineData(Dataset):
    def __init__(self, n):
        self.x = torch.rand(n, 1) * 4 - 2                  # x in [-2, 2]
        self.y = torch.sin(3 * self.x) + 0.1 * torch.randn(n, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


data = SineData(5000)
gen = torch.Generator().manual_seed(0)
train_set, val_set = random_split(data, [4000, 1000], generator=gen)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)

model = MLP().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
loss_fn = nn.MSELoss()


def evaluate(loader):
    model.eval()                       # switch layers to evaluation behavior
    total, count = 0.0, 0
    with torch.no_grad():              # no gradient graph needed to just measure
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += loss_fn(model(x), y).item() * len(x)
            count += len(x)
    return total / count


for epoch in range(61):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    if epoch % 10 == 0:
        tr = evaluate(train_loader)
        va = evaluate(val_loader)
        print(f"epoch {epoch:3d}  train {tr:.4f}  val {va:.4f}")
