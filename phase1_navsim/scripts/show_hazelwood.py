"""Many Hazelwood scenarios at once: for each, a plan picture (human vs TransFuser) and an animated
GIF of all 8 cameras over the whole ~7 s clip, plus one contact sheet of every plan.

Usage (navsim env, from ~/projects/imaginedrive):
  python phase1_navsim/scripts/show_hazelwood.py <checkpoint.ckpt> [N] [MAP]
N scenarios (default 10), MAP substring (default pittsburgh-hazelwood). One scenario per log,
so the clips come from different drives and different streets.
Output folder: ~/runs/navsim/hazelwood/
"""
import glob, math, os, random, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from omegaconf import OmegaConf
from hydra.utils import instantiate

from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig
from navsim.visualization.plots import plot_cameras_frame, plot_bev_with_agent, frame_plot_to_gif
from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig

ckpt = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
place = sys.argv[3] if len(sys.argv) > 3 else "pittsburgh-hazelwood"
out = Path.home() / "runs/navsim/hazelwood"
out.mkdir(parents=True, exist_ok=True)

root = Path(os.environ["OPENSCENE_DATA_ROOT"])
devkit = os.environ["NAVSIM_DEVKIT_ROOT"]
yaml = glob.glob(f"{devkit}/navsim/planning/script/config/**/scene_filter/navtest.yaml", recursive=True)[0]
loader = SceneLoader(root / "navsim_logs/test", root / "sensor_blobs/test", instantiate(OmegaConf.load(yaml)),
                     sensor_config=SensorConfig.build_all_sensors())

by_log = {}
for t, frames in loader.scene_frames_dicts.items():
    if place in str(frames[0].get("map_location", "")):
        by_log.setdefault(frames[0]["log_name"], []).append(t)
rng = random.Random(0)
logs = sorted(by_log)
rng.shuffle(logs)
tokens = [rng.choice(by_log[l]) for l in logs[:n]]
print(f"{sum(map(len, by_log.values()))} '{place}' scenarios in {len(by_log)} drives; rendering {len(tokens)}", flush=True)

agent = TransfuserAgent(TransfuserConfig(), lr=1e-4, checkpoint_path=ckpt)
agent.initialize()

plans = []
for i, token in enumerate(tokens, 1):
    scene = loader.get_scene_from_token(token)
    tag = f"{i:02d}_{token}"
    fig, ax = plot_bev_with_agent(scene, agent)
    ax.set_title(f"#{i}  {scene.scene_metadata.map_name}\n{token}", fontsize=9)
    p = out / f"{tag}_plan.png"
    fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig)
    plans.append(p)
    frames = [k for k, f in enumerate(scene.frames) if f.cameras is not None and f.cameras.cam_f0.image is not None]
    try:
        frame_plot_to_gif(str(out / f"{tag}_cameras.gif"), plot_cameras_frame, scene, frames, duration=500)
        gif = f"{len(frames)} frames"
    except Exception as e:                      # a missing camera image should not stop the batch
        gif = f"no gif ({type(e).__name__})"
    plt.close("all")
    print(f"[{i}/{len(tokens)}] {token}  plan + {gif}", flush=True)

ims = [Image.open(p).convert("RGB") for p in plans]
w, h = max(im.width for im in ims), max(im.height for im in ims)
cols = min(5, len(ims)); rows = math.ceil(len(ims) / cols)
sheet = Image.new("RGB", (cols * w, rows * h), "white")
for k, im in enumerate(ims):
    sheet.paste(im, ((k % cols) * w, (k // cols) * h))
sheet.save(out / "00_all_plans.png")
print(f"Done: {out}/00_all_plans.png plus one plan PNG and one camera GIF per scenario", flush=True)
