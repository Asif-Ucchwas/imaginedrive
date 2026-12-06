"""Render one navtest scenario: the 8 cameras + bird's-eye view, and TransFuser's plan vs the human's.

Usage (navsim env, from ~/projects/imaginedrive):
  python phase1_navsim/scripts/show_scenario.py <checkpoint.ckpt> [CITY] [SEED]
CITY is a substring of the map name: pittsburgh, boston, vegas, singapore (default pittsburgh).
Writes ~/runs/navsim/scenario_cameras.png and ~/runs/navsim/scenario_plan.png
"""
import glob, os, random, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from omegaconf import OmegaConf
from hydra.utils import instantiate

from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig
from navsim.visualization.plots import plot_cameras_frame, plot_bev_with_agent
from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from navsim.agents.transfuser.transfuser_config import TransfuserConfig

ckpt = sys.argv[1]
city = sys.argv[2] if len(sys.argv) > 2 else "pittsburgh"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
out = Path.home() / "runs/navsim"

root = Path(os.environ["OPENSCENE_DATA_ROOT"])
devkit = os.environ["NAVSIM_DEVKIT_ROOT"]
yaml = glob.glob(f"{devkit}/navsim/planning/script/config/**/scene_filter/navtest.yaml", recursive=True)[0]
scene_filter = instantiate(OmegaConf.load(yaml))

print("Loading navtest scene list (about a minute)...", flush=True)
loader = SceneLoader(root / "navsim_logs/test", root / "sensor_blobs/test", scene_filter,
                     sensor_config=SensorConfig.build_all_sensors())
tokens = [t for t, frames in loader.scene_frames_dicts.items() if city in str(frames[0].get("map_location", ""))]
print(f"{len(tokens)} of {len(loader.tokens)} navtest scenarios are in '{city}'", flush=True)
if not tokens:
    print("No city match, picking from all navtest scenarios", flush=True)
    tokens = loader.tokens
token = random.Random(seed).choice(tokens)
scene = loader.get_scene_from_token(token)
print(f"Scenario token {token}, map {scene.scene_metadata.map_name}", flush=True)

agent = TransfuserAgent(TransfuserConfig(), lr=1e-4, checkpoint_path=ckpt)
agent.initialize()

frame = scene.scene_metadata.num_history_frames - 1      # "now": the last frame the model sees
fig, _ = plot_cameras_frame(scene, frame)
fig.savefig(out / "scenario_cameras.png", dpi=110, bbox_inches="tight")
fig, ax = plot_bev_with_agent(scene, agent)
ax.set_title(f"{scene.scene_metadata.map_name}  |  token {token}\nhuman driver vs TransFuser, next 4 s")
fig.savefig(out / "scenario_plan.png", dpi=130, bbox_inches="tight")
print(f"Saved {out}/scenario_cameras.png and {out}/scenario_plan.png", flush=True)
