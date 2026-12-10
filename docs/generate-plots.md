```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Rebuild PNGs from committed npz (every run, or one directory)
bash scripts/rebuild_plots.sh
bash scripts/rebuild_plots.sh results/2026-12-09_172607_gym_cliff_gymnasium

# Rebuild the results slides
.venv/bin/python slides/build_results_slides.py
```
