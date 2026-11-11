import time
import torch
from torch.utils.data import Dataset, DataLoader


class SlowData(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        time.sleep(0.002)                        # pretend to read and decode an image
        return torch.randn(3, 64, 64), torch.randn(1)


def run(num_workers):
    loader = DataLoader(SlowData(2000), batch_size=64,
                        num_workers=num_workers, pin_memory=True)
    t0 = time.time()
    for x, y in loader:
        x = x.to("cuda", non_blocking=True)      # hand each batch to the GPU
    torch.cuda.synchronize()
    return time.time() - t0


if __name__ == "__main__":
    run(0)                                       # warm-up so CUDA start-up is not timed
    for w in [0, 2, 4, 8]:
        print(f"num_workers={w}   {run(w):.2f} s per pass")
