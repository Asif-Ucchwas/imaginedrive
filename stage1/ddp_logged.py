import argparse
import json
import os
import subprocess
import time
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

SEED = 0
LR = 3e-3
BATCH = 32


class SineData(Dataset):
    def __init__(self, n):
        self.x = torch.rand(n, 1) * 4 - 2
        self.y = torch.sin(3 * self.x) + 0.1 * torch.randn(n, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], i


def git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "no-git"


def save_checkpoint(path, model, optimizer, epoch):
    tmp = path + ".tmp"
    torch.save({
        "model": model.module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--run-dir", default="runs/exp1")
    args = parser.parse_args()

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()

    if rank == 0:
        os.makedirs(args.run_dir, exist_ok=True)
    dist.barrier()
    ckpt_path = os.path.join(args.run_dir, "ckpt_latest.pt")

    writer = None
    if rank == 0:
        writer = SummaryWriter(os.path.join(args.run_dir, "tb"))
        cfg_path = os.path.join(args.run_dir, "config.json")
        if not os.path.exists(cfg_path):
            config = {
                "seed": SEED,
                "lr": LR,
                "batch_per_process": BATCH,
                "world_size": world,
                "effective_batch": BATCH * world,
                "torch": torch.__version__,
                "git_commit": git_commit(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(cfg_path, "w") as f:
                json.dump(config, f, indent=2)

    torch.manual_seed(SEED)
    data = SineData(2000)

    model = nn.Sequential(
        nn.Linear(1, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 1),
    )
    model = DDP(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    loss_fn = nn.MSELoss()

    start_epoch = 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.module.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        if rank == 0:
            print(f"restarted from checkpoint at epoch {ckpt['epoch']}", flush=True)
    dist.barrier()

    sampler = DistributedSampler(data, shuffle=True)
    loader = DataLoader(data, batch_size=BATCH, sampler=sampler)

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        t0 = time.time()
        total, n = 0.0, 0
        for step, (x, y, idx) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
            n += 1
            if rank == 0:
                gstep = epoch * len(loader) + step
                writer.add_scalar("train/loss", loss.item(), gstep)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], gstep)
        if rank == 0:
            sps = len(data) / (time.time() - t0)
            writer.add_scalar("speed/samples_per_sec", sps, epoch)
            print(f"epoch {epoch}  mean loss {total / n:.4f}  {sps:.0f} samples/s", flush=True)
            save_checkpoint(ckpt_path, model, optimizer, epoch)
        dist.barrier()

    if rank == 0:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
