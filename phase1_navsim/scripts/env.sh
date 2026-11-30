# Source this before any Phase 1 script:  source phase1_navsim/scripts/env.sh
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$HOME/data/navsim/maps"
export NAVSIM_EXP_ROOT="$HOME/runs/navsim"
export NAVSIM_DEVKIT_ROOT="$HOME/projects/navsim"   # navsim repo, branch v1.1
export OPENSCENE_DATA_ROOT="$HOME/data/navsim"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate navsim
