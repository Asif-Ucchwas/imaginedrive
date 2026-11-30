#!/usr/bin/env python
"""Verify the NAVSIM data and caches used in Phase 1, and write DATA_REPORT.md.

Read-only. Checks:
  1. maps: version file + 4 city folders
  2. logs: .pkl counts for trainval and test
  3. sensor blobs: every log folder has 8 cameras + MergedPointCloud, none empty,
     camera frame counts agree within a log
  4. random sample of images (fully decoded) and LiDAR files (non-empty, readable)
  5. caches: metric cache scenes == 12,146 (navtest), training cache samples
     == 103,288 (navtrain), both cache files present; a sample of .gz files
     decompressed end to end

Usage: python verify_navsim_data.py [--out REPORT.md] [--sample 300] [--workers 32]
"""
import argparse, datetime, gzip, os, random, sys
from multiprocessing import Pool
from pathlib import Path

DATA = Path(os.environ.get("OPENSCENE_DATA_ROOT", Path.home() / "data/navsim"))
EXP = Path(os.environ.get("NAVSIM_EXP_ROOT", Path.home() / "runs/navsim"))
CAMS = ["CAM_F0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_R0", "CAM_R1", "CAM_R2", "CAM_B0"]
LIDAR = "MergedPointCloud"
CITIES = ["sg-one-north", "us-ma-boston", "us-nv-las-vegas-strip", "us-pa-pittsburgh-hazelwood"]
EXPECT = {"navtest_scenes": 12146, "navtrain_samples": 103288}

results = []          # (check, ok, detail)


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def scan_log(log_dir):
    """Return (log name, {subfolder: n_files}, missing subfolders)."""
    counts, missing = {}, []
    for sub in CAMS + [LIDAR]:
        p = log_dir / sub
        if not p.is_dir():
            missing.append(sub)
            continue
        counts[sub] = sum(1 for e in os.scandir(p) if e.is_file())
    return log_dir.name, counts, missing


def check_image(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()                       # full decode catches truncated files
        return None
    except Exception as e:
        return f"{path}: {e}"


def check_lidar(path):
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            n = len(f.read())
        return None if size > 0 and n == size else f"{path}: size {size}, read {n}"
    except Exception as e:
        return f"{path}: {e}"


def check_gz(path):
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return None
    except Exception as e:
        return f"{path}: {e}"


def sensor_split(split, pool, sample, rng):
    root = DATA / "sensor_blobs" / split
    logs = sorted(p for p in root.iterdir() if p.is_dir())
    scans = pool.map(scan_log, logs, chunksize=4)
    bad_missing = [(n, m) for n, _, m in scans if m]
    bad_empty = [(n, k) for n, c, _ in scans for k, v in c.items() if v == 0]
    uneven = [n for n, c, _ in scans if len({c[k] for k in CAMS if k in c}) > 1]
    n_img = sum(c.get(k, 0) for _, c, _ in scans for k in CAMS)
    n_pcd = sum(c.get(LIDAR, 0) for _, c, _ in scans)
    check(f"{split}: every log has 8 cameras + LiDAR", not bad_missing,
          f"{len(logs)} logs" + (f", missing in {bad_missing[:3]}" if bad_missing else ""))
    check(f"{split}: no empty sensor folders", not bad_empty,
          f"{n_img:,} images, {n_pcd:,} LiDAR files" + (f", empty: {bad_empty[:3]}" if bad_empty else ""))
    check(f"{split}: camera frame counts agree within each log", not uneven,
          f"{len(uneven)} logs differ" + (f", e.g. {uneven[:3]}" if uneven else ""))

    # random sample: pick logs, then a file per camera / LiDAR
    imgs, pcds = [], []
    for log in rng.sample(logs, min(sample, len(logs))):
        cam = log / rng.choice(CAMS)
        files = [e.path for e in os.scandir(cam) if e.is_file()]
        if files:
            imgs.append(Path(rng.choice(files)))
        lid = [e.path for e in os.scandir(log / LIDAR) if e.is_file()]
        if lid:
            pcds.append(Path(rng.choice(lid)))
    img_err = [e for e in pool.map(check_image, imgs) if e]
    pcd_err = [e for e in pool.map(check_lidar, pcds) if e]
    check(f"{split}: sampled images decode", not img_err, f"{len(imgs)} checked" + (f", errors: {img_err[:2]}" if img_err else ""))
    check(f"{split}: sampled LiDAR files readable", not pcd_err, f"{len(pcds)} checked" + (f", errors: {pcd_err[:2]}" if pcd_err else ""))
    return len(logs), n_img, n_pcd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="DATA_REPORT.md")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    print(f"data: {DATA}\nruns: {EXP}\n")

    # 1. maps
    maps = DATA / "maps"
    present = [c for c in CITIES if (maps / c).is_dir()]
    check("maps: version file + 4 cities", (maps / "nuplan-maps-v1.0.json").is_file() and len(present) == 4,
          ", ".join(present))

    # 2. logs
    n_logs = {}
    for split in ["trainval", "test"]:
        n_logs[split] = len(list((DATA / "navsim_logs" / split).glob("*.pkl")))
        check(f"logs: {split} .pkl files present", n_logs[split] > 0, f"{n_logs[split]} files")

    with Pool(a.workers) as pool:
        # 3-4. sensors
        sens = {s: sensor_split(s, pool, a.sample, rng) for s in ["trainval", "test"]}

        # 5. caches
        mc = list((EXP / "metric_cache").glob("*/*/*/metric_cache.pkl"))
        check("metric cache: navtest scenes", len(mc) == EXPECT["navtest_scenes"],
              f"{len(mc):,} (expected {EXPECT['navtest_scenes']:,})")
        tc_dirs = [p for p in (EXP / "training_cache").glob("*/*") if p.is_dir()]
        complete = [p for p in tc_dirs if (p / "transfuser_feature.gz").is_file() and (p / "transfuser_target.gz").is_file()]
        check("training cache: navtrain samples", len(tc_dirs) == EXPECT["navtrain_samples"],
              f"{len(tc_dirs):,} (expected {EXPECT['navtrain_samples']:,})")
        check("training cache: feature + target in every sample", len(complete) == len(tc_dirs),
              f"{len(tc_dirs) - len(complete)} incomplete")
        gz = [p / f for p in rng.sample(complete, min(100, len(complete)))
              for f in ("transfuser_feature.gz", "transfuser_target.gz")]
        gz_err = [e for e in pool.map(check_gz, gz) if e]
        check("training cache: sampled .gz files decompress", not gz_err,
              f"{len(gz)} checked" + (f", errors: {gz_err[:2]}" if gz_err else ""))

    n_pass = sum(ok for _, ok, _ in results)
    lines = [
        "# NAVSIM data verification", "",
        f"Run: {datetime.datetime.now():%Y-%m-%d %H:%M}, data root `{DATA}`, sample seed {a.seed}.",
        f"Result: **{n_pass} of {len(results)} checks passed.**", "",
        "| Split | Logs (.pkl) | Sensor log folders | Camera images | LiDAR files |",
        "|---|---|---|---|---|",
    ]
    for s in ["trainval", "test"]:
        nl, ni, npc = sens[s]
        lines.append(f"| {s} | {n_logs[s]:,} | {nl:,} | {ni:,} | {npc:,} |")
    lines += ["", "trainval sensor folders cover only the logs that navtrain uses, so they are fewer than the trainval .pkl logs.", "",
              "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in results]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"\n{n_pass}/{len(results)} checks passed. Report: {a.out}")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
