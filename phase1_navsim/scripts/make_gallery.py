"""Put the Hazelwood visuals into the repo and show them next to the text on GitHub.

Copies the overview sheet plus N scenarios (plan PNG + 8-camera GIF) into phase1_navsim/media/,
then writes a gallery section into phase1_navsim/README.md (plan and camera clip side by side)
and a short teaser into the top-level README.md. Re-running replaces the sections, never duplicates.

Usage (from ~/projects/imaginedrive):  python phase1_navsim/scripts/make_gallery.py [N]
"""
import re, shutil, sys
from pathlib import Path

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
src = Path.home() / "runs/navsim/hazelwood"
repo = Path(__file__).resolve().parents[2]
media = repo / "phase1_navsim/media"
media.mkdir(parents=True, exist_ok=True)
MAX_MB = 10                                   # keep the repo light; GitHub shows files this size fine

shutil.copy(src / "00_all_plans.png", media / "00_all_plans.png")
rows = []
for plan in sorted(src.glob("[0-9][0-9]_*_plan.png"))[:n]:
    tag = plan.name[: -len("_plan.png")]
    gif = src / f"{tag}_cameras.gif"
    shutil.copy(plan, media / plan.name)
    cam = ""
    if gif.exists() and gif.stat().st_size <= MAX_MB * 1e6:
        shutil.copy(gif, media / gif.name)
        cam = gif.name
    elif gif.exists():
        print(f"skipped {gif.name}: {gif.stat().st_size / 1e6:.1f} MB > {MAX_MB} MB")
    rows.append((tag, plan.name, cam))

credit = ("Data: NAVSIM / OpenScene, built on nuPlan by Motional, used under CC BY-NC-SA 4.0 "
          "(non-commercial). Model: TransFuser trained by me on the RICS lab server.")

def put(readme, start, end, body):
    text = readme.read_text() if readme.exists() else ""
    block = f"{start}\n{body}\n{end}"
    if start in text:
        text = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda m: block, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    readme.write_text(text)

g = ["## Seeing it drive: Pittsburgh, Hazelwood", "",
     "Each row is one real 7-second moment from the navtest set, recorded in Pittsburgh's hilly "
     "Hazelwood neighborhood. **Left:** top-down view; the human driver's actual path and "
     "TransFuser's planned path for the next 4 seconds. **Right:** all 8 car cameras over the clip, "
     "with the top-down map in the middle.", "",
     "| Plan: human vs TransFuser | 8 cameras |", "|---|---|"]
for tag, plan, cam in rows:
    right = f'<img src="media/{cam}" width="420">' if cam else "(clip too large for the repo)"
    g.append(f'| <img src="media/{plan}" width="320"><br>`{tag[3:]}` | {right} |')
g += ["", "All scenarios at a glance:", "", '<img src="media/00_all_plans.png" width="100%">', "",
      f"<sub>{credit} Made with `scripts/show_hazelwood.py`; gallery by `scripts/make_gallery.py`.</sub>"]
put(repo / "phase1_navsim/README.md", "<!-- gallery:start -->", "<!-- gallery:end -->", "\n".join(g))

t = ["## Phase 1 in pictures", "",
     f'<img src="phase1_navsim/media/{rows[0][1]}" width="300"> '
     + (f'<img src="phase1_navsim/media/{rows[0][2]}" width="420">' if rows and rows[0][2] else ""), "",
     "TransFuser's plan vs the human driver, Hazelwood, Pittsburgh. "
     "More in [phase1_navsim/README.md](phase1_navsim/README.md#seeing-it-drive-pittsburgh-hazelwood).", "",
     f"<sub>{credit}</sub>"]
put(repo / "README.md", "<!-- teaser:start -->", "<!-- teaser:end -->", "\n".join(t))

total = sum(f.stat().st_size for f in media.iterdir()) / 1e6
print(f"{len(rows)} scenarios in phase1_navsim/media ({total:.1f} MB); READMEs updated")
