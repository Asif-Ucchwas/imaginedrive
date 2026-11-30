# Lab server (RICS Lab, Lamar University)

| Item | Value |
|---|---|
| GPUs | 4x NVIDIA A100 PCIe, 40 GB each |
| Driver / CUDA | 595.99.02 / 13.2 |
| CPU | 2x Intel Xeon Gold 5220R: 48 cores, 96 threads, 2 NUMA nodes |
| RAM | 372 GB |
| Storage | 3.5 TB SSD (3.3 TB free at start) |
| OS | Ubuntu 26.04.1 LTS |
| Scheduler | none; jobs run in tmux |
| Containers | none, no root: environments are conda (Miniforge) in $HOME |

Smoke test (PyTorch 2.15, bf16 8192x8192 matmul): 181-204 TFLOPS per GPU,
58-65% of the 312 TFLOPS peak, normal for 250 W PCIe cards. NCCL all_reduce
across 4 GPUs: correct.
