"""Phase 1 gate: a multi-GPU DDP job resumes cleanly from its checkpoint.

One script, three modes (run by resume_test.sh):
  reference  uninterrupted run, all epochs
  crash      same run, but every rank hard-exits right after the checkpoint at --crash-at-epoch
  resume     relaunch on the crashed run's folder; it must pick up at the next epoch

The test passes if the resumed run ends with exactly the same weights and per-epoch
losses as the reference run. Deterministic settings make that comparison exact:
fixed data and seed, DistributedSampler.set_epoch, deterministic CUDA kernels.

Launch: torchrun --nproc_per_node=4 resume_test_ddp.py --run-dir DIR [--crash-at-epoch K]
"""
import argparse, csv, hashlib, json, os, time
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False

SEED, LR, BATCH, N = 0, 3e-3, 256, 200_000


def make_data():
    g = torch.Generator().manual_seed(SEED)
    x = torch.rand(N, 1, generator=g) * 4 - 2
    y = torch.sin(3 * x) + 0.1 * torch.randn(N, 1, generator=g)
    return TensorDataset(x, y)


def make_model():
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))


def weights_digest(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def save_checkpoint(path, model, opt, sched, epoch):
    tmp = path + ".tmp"                                   # write, then rename: never a half file
    torch.save({"model": model.module.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "epoch": epoch}, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--crash-at-epoch", type=int, default=-1)
    ap.add_argument("--reset-optimizer", action="store_true",
                    help="negative control: resume weights and schedule but start AdamW from scratch")
    a = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device(f"cuda:{local}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)

    os.makedirs(a.run_dir, exist_ok=True)
    ckpt = os.path.join(a.run_dir, "ckpt_latest.pt")
    metrics = os.path.join(a.run_dir, "metrics.csv")

    data = make_data()
    model = DDP(make_model().to(dev), device_ids=[local] if use_cuda else None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.MSELoss()

    start = 0
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev)
        model.module.load_state_dict(c["model"])
        if not a.reset_optimizer:
            opt.load_state_dict(c["optimizer"])
        sched.load_state_dict(c["scheduler"]); start = c["epoch"] + 1
        if rank == 0:
            extra = " (optimizer state DROPPED on purpose)" if a.reset_optimizer else ""
            print(f"RESUMED from checkpoint of epoch {c['epoch']}, continuing at epoch {start}{extra}", flush=True)
    elif rank == 0:
        with open(os.path.join(a.run_dir, "config.json"), "w") as f:
            json.dump({"world_size": world, "backend": "nccl" if use_cuda else "gloo",
                       "batch_per_gpu": BATCH, "effective_batch": BATCH * world, "lr": LR,
                       "epochs": a.epochs, "samples": N, "torch": torch.__version__,
                       "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
                      f, indent=2)
        with open(metrics, "w") as f:
            f.write("epoch,mean_loss,lr,seconds\n")
    dist.barrier()

    # Warm-up pass, no optimizer step: DDP reorders its gradient buckets after the first backward
    # of every launch. Doing that on a throwaway batch means every real step (fresh run or resumed)
    # uses the same bucket layout, so the all-reduce sums in the same order.
    wx, wy = data.tensors[0][:BATCH].to(dev), data.tensors[1][:BATCH].to(dev)
    loss_fn(model(wx), wy).backward()
    opt.zero_grad(set_to_none=True)
    dist.barrier()

    sampler = DistributedSampler(data, shuffle=True, seed=SEED)
    loader = DataLoader(data, batch_size=BATCH, sampler=sampler)
    for epoch in range(start, a.epochs):
        sampler.set_epoch(epoch)                         # same shuffle as the uninterrupted run
        t0, total, n = time.time(), torch.zeros(2, device=dev), 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()                              # DDP all-reduces gradients here
            opt.step()
            total += torch.stack([loss.detach() * len(x), torch.tensor(float(len(x)), device=dev)])
        lr = opt.param_groups[0]["lr"]
        sched.step()
        dist.all_reduce(total)                           # mean loss over all 4 GPUs
        if rank == 0:
            mean = (total[0] / total[1]).item()
            with open(metrics, "a") as f:
                f.write(f"{epoch},{mean:.10f},{lr:.8f},{time.time() - t0:.3f}\n")
            print(f"epoch {epoch:2d}  loss {mean:.6f}", flush=True)
            save_checkpoint(ckpt, model, opt, sched, epoch)
        dist.barrier()
        if epoch == a.crash_at_epoch:
            if rank == 0:
                print(f"SIMULATED CRASH after epoch {epoch} (all ranks exit without cleanup)", flush=True)
            os._exit(17)                                 # like a power cut: no clean shutdown

    if rank == 0:
        with open(os.path.join(a.run_dir, "final_weights.txt"), "w") as f:
            f.write(weights_digest(model.module) + "\n")
        torch.save(model.module.state_dict(), os.path.join(a.run_dir, "final_model.pt"))
        print("FINISHED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
