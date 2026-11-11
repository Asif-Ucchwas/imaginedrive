import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# data: y = 3x + 1 + noise
x = torch.randn(1000, 1, device=device)
y = 3 * x + 1 + 0.1 * torch.randn(1000, 1, device=device)

model = nn.Linear(1, 1).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
loss_fn = nn.MSELoss()

for step in range(301):
    optimizer.zero_grad(set_to_none=True)   # clear old gradients
    pred = model(x)                          # forward pass
    loss = loss_fn(pred, y)                  # how wrong are we?
    loss.backward()                          # gradient for each parameter
    optimizer.step()                         # one downhill step
    if step % 50 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")

w = model.weight.item()
b = model.bias.item()
print(f"learned w={w:.3f} b={b:.3f}  (true: w=3, b=1)")
