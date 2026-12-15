# Camden policy vs yaw tracking (evaluation only, 2026-12-13)

- `camden_branch/`: clean clone of `mappo_6_camden` at 8051996. Nothing in it was edited. Not tracked in git; recreate it from this folder with
  `git clone -b mappo_6_camden https://github.com/camdenwarme/AME-505-Group-6-Turbines.git camden_branch`, then `git -C camden_branch checkout 8051996`.
- `eval/`: evaluation code. `results/`: CSVs, figures, videos, per-step data for every episode. Not tracked in git; the scripts regenerate it.

**Policy:** `camden_working_policy`, a linear blend of seven fixed-direction policies (255-285 deg), trained at 8 m/s.
**Farm:** Camden's layout, six 130 m rotors, 500 m x 250 m spacing. 800 s episodes, 4 s steps.

**Baselines**
- Yaw tracker, 3 deg/s: faces the locally measured wind (the baseline in Camden's notebook). Main comparison.
- Yaw tracker, 6 deg/s: faces the ambient wind with the policy's own yaw limit and wind signal. Fairness check.

**Wind** (dynamic winds all stay within 6-10 m/s and 270 +/- 15 deg)
- Constant: 13 directions x 5 speeds (a fixed grid, no seeds).
- Linear interpolation: the existing model, random knots every 120 s, 60 seeds.
- Gaussian gust: 2-5 Gaussian-shaped pulses in time (sigma 20-60 s) on a steady base wind, 60 seeds.
- Sinusoidal: independent speed and direction sines, 50-100% of the bounds, periods 200-800 s, 60 seeds.

## Rerun (from `eval/`, with the project's .venv python)

    python run_eval.py --seeds 60 --workers 14      # skips finished episodes
    python make_report.py                           # CSVs and figures
    python wake_video.py --model gust --seed 7 --stride 2 --fps 10
    python wake_video.py --model constant --speed 8 --direction 272.5 --stride 2 --fps 10

The video shows OFF's dynamic wake solution at hub height, solved on a 125 m node grid and blended between nodes.

Editable paired dot plots (`results/paired_dot_plots.xlsx`, native Excel charts):

    uv run --no-project --with xlsxwriter python make_paired_xlsx.py   # overwrites the workbook, including manual edits
    powershell -ExecutionPolicy Bypass -File export_paired_png.ps1     # PNG copies, needs Excel

Figures 1-9 as native Excel charts (`results/figures_1_to_9.xlsx`):

    uv run --no-project --with xlsxwriter --with pandas --with matplotlib --with pyyaml python make_figures_xlsx.py   # overwrites manual edits

Numbers behind report section 4.2 (run from `eval/` with the AME-505-Group-6-Turbines `.venv` python): `data_inspection.py`, `data_inspection_response.py`, `reward_weights.py`.
