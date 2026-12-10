```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Rebuild PNGs from committed npz (every run, or one directory)
bash scripts/rebuild_plots.sh
bash scripts/rebuild_plots.sh results/2026-12-01_225037_gym_cliff

# Rebuild the proposal slides
.venv/bin/python slides/build_slides.py
```