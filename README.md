# Seamless Indoor-Outdoor UAV Trajectory Reconstruction

Simulation code and results for the article "Seamless Indoor-Outdoor Trajectory Reconstruction of UAVs From Recovered Flight Logs With Context-Aware Handover and GNSS Spoofing Detection" (M. A. Khan, submitted to the IEEE Journal of Indoor and Seamless Positioning and Navigation).

## Contents

- `sim/env.py`: facility (hangar, tunnel, warehouse), reference flight, sensor simulator (IMU, barometer, magnetometer, optical flow, UWB, GNSS) and spoofing scenarios
- `sim/estimators.py`: context HMM with spoof guard, EKF baselines, proposed context-aware robust smoother with GNSS integrity tests
- `sim/run_mc.py`: Monte Carlo driver (`calib`, `main`, `sens` modes)
- `sim/analyze.py`, `sim/make_tables.py`, `sim/make_figures.py`: aggregation, LaTeX tables and figures
- `sim/out/`: per-run results (`main.json.gz`, `calib.json`, `sens.json`), the summary used in the article (`summary.json`, `analyze.txt`) and the meaconing example run
- `paper/figures/`: the figures as they appear in the article

## Requirements

Python 3.9 or later with numpy, scipy and matplotlib.

## Reproduce

    cd sim
    python run_mc.py out/calib.json calib
    python run_mc.py out/main.json main 100
    python run_mc.py out/sens.json sens 30
    python analyze.py
    python make_tables.py ../paper
    python make_figures.py ../paper/figures

`analyze.py` reads `out/main.json`, or `out/main.json.gz` if the uncompressed file is absent, so the summary can be regenerated from the stored runs without re-running the Monte Carlo.

Seeds: 3000-3099 (main test runs), 6000-6049 (industrial IMU), 9000-9029 (sensitivity), 20000-20019 and 25000-25009 (protection-level calibration). The test seeds were not used during development.

## License

MIT License. See `LICENSE`.
