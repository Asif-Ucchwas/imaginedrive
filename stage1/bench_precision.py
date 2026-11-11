import time
import torch
import torch.nn as nn

device = "cuda"


def make_model():
    layers = []
    for _ in range(6):
        layers += [nn.Linear(4096, 4096), nn.ReLU()]
    return nn.Sequential(*layers).to(device)


def bench(use_bf16, steps=50, warmup=10):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(512, 4096, device=device)
    y = torch.randn(512, 4096, device=device)
    for i in range(steps + warmup):
        if i == warmup:                      # skip warm-up steps in the timing
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ((model(x) - y) ** 2).mean()
        else:
            loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()                 # wait for the GPU before stopping the clock
    ms = (time.time() - t0) / steps * 1000
    gb = torch.cuda.max_memory_allocated() / 2**30
    return ms, gb


ms32, gb32 = bench(False)
ms16, gb16 = bench(True)
print(f"float32   {ms32:7.1f} ms/step   peak memory {gb32:.2f} GB")
print(f"bfloat16  {ms16:7.1f} ms/step   peak memory {gb16:.2f} GB")
print(f"speedup   {ms32 / ms16:.2f}x")
