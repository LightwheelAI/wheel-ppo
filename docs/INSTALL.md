# Installation

Use Linux x86-64, Python 3.12 and an NVIDIA GPU that supports Isaac Sim RTX rendering and CUDA. The pinned runtime uses Isaac Lab 3.0.0b2, Isaac Sim 6.0.1.0, Newton 1.4.0, Warp 1.17.0 and PyTorch 2.10.0+cu128. The standalone checkout passed the asset and CUDA preflight and ran the head-camera PPO pilot on this stack. [Dependency pins](../requirements/sim-distributions.txt) · [Runtime packages](../requirements/sim-python.txt) · [Pilot report](../validation/ppo-pilot/README.md)

```bash
git lfs install --local
git lfs pull
python3.12 -m venv .venv
source .venv/bin/activate
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
bash scripts/install_sim.sh
python scripts/check_env.py
```

The installer selects the pinned distributions separately from their runtime dependencies. Keep that sequence to preserve the tested CUDA and physics versions. Use local disk for the environment and package cache. The first RTX run also compiles shaders and may take several minutes before the first step. [Installer](../scripts/install_sim.sh) · [Preflight](../scripts/preflight.py)

The asset manifest supplies SHA-256 hashes for the runtime assets. Set `ROBOFINALS_ASSET_ROOT` to the directory containing `assets/` and `configs/` when mounting resources separately. The scene's OmniPBR, OmniSurface and OmniGlass materials are supplied by Isaac Sim. [Asset manifest](../assets/manifest.json) · [USD dependency report](../validation/usd-dependencies.json)
