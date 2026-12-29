# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A collection of standalone hydrodynamics simulations with live visualization. Each top-level script is self-contained: physics, numerics, rendering and CLI live in one file, and the scripts do not import from each other. The `src/project_hydrodynamics` package is only the uv scaffold (a hello-world `main`), so it is not where the simulations live.

Docstrings, comments, CLI help text and on-screen labels are written in **Dutch**. Keep new text in Dutch to match.

## Environment and commands

- Python 3.14, managed with **uv** (`uv.lock`, `.python-version`). Dependencies: numpy, scipy, matplotlib, pyvista.
- Install: `uv sync`
- Run a script: `uv run python <script>.py [options]`. Each script's module docstring ("Gebruik") lists example invocations.
- There is no test suite, linter or formatter config. The only automated check is `uv run python ball_in_waves_3d.py --selftest`, which runs headless: it checks equilibrium draft against Archimedes for several ball densities and reports time per step.
- Saving output: `--save file.gif` / `--save file.mp4` renders off-screen. With matplotlib, mp4 needs ffmpeg; with pyvista, it needs imageio-ffmpeg.

## Scripts

| Script | Model | Rendering |
|---|---|---|
| `ball_in_waves.py` | 1D Boussinesq (Peregrine, flat bed) + floating 2D cylinder (x, z DOF) | matplotlib `FuncAnimation`, side view |
| `ball_in_waves_3d.py` | 2D Boussinesq on Arakawa C grid + floating sphere (x, y, z DOF), two-way coupled | pyvista, interactive 3D (keys `d` = drop ball again, `k` = toggle colouring) |
| `haven_golven.py` | 2D linear wave equation `u_tt = c²∇²u − damping` in a square harbour with an opening | pyvista 3D surface of the harbour interior only |
| `zeilboot.html` | Zeilboot voor anker: lineaire golven (JONSWAP, eindige diepte), jacht of catamaran (`BOTEN`) met 6 vrijheidsgraden, ankerketting van puntmassa's | WebGL 2, alleen HTML (geen Python-versie) |
| `kust_golven.html` | Golven schuin naar de kust: niet-hydrostatisch ondiepwatermodel met één laag (Stelling & Zijlema, zoals SWASH), variabele bodem (`KUSTEN`), breking en droogvallend strand; langs de kust periodiek | WebGL 2, alleen HTML (geen Python-versie) |

`zeilboot.html` and `kust_golven.html` split into `<script id="model">` (physics, no DOM, can be run headless with a JS engine) and a second script with rendering and controls. On-screen text of the HTML pages is English; code comments are Dutch.

## Architecture of the ball-in-waves scripts

Both share the same structure: a `@dataclass Params` holding every physical and numerical parameter, plus `Water`, `Ball` and `Simulation` (which owns both and has `advance()`). Below that sits a render layer (`build_figure` / `build_scene` + `run_gui`) and an argparse `main()` that overrides `Params` fields. To add a new parameter, add it to `Params` first, then wire it into a CLI flag.

Numerics that matter when changing the code:
- **Staggered grid**: `eta` at cell centres and velocities on cell faces (`u` has shape `nx+1`, and in 3D `v` has shape `ny+1`). Use the face coordinates `xf`/`yf` for velocities.
- **Forward-backward time stepping.** The dispersion term `(1 − h²/3 ∇∇·)` makes the velocity update implicit. It is factorized **once** at construction with `scipy.sparse.linalg.splu` (tridiagonal in 1D, a coupled SPD system for `(u_t, v_t)` in 2D). If you change the grid, depth or boundary handling, the factorization must be rebuilt.
- **Boundaries**: a piston wavemaker on the left. The wavemaker uses the model's own dispersive phase speed, solved with `brentq`. Sponge layers on the other sides absorb waves.
- **Ball forces**: gravity, pressure integrated over the wetted surface, Morison added mass, quadratic drag relative to local water velocity, and a soft horizontal mooring (`mooring_period`; `--free` sets it to 0).
- **Coupling**: the 1D version is one-way and uses a linear radiation-damping term. The 3D version feeds the ball's displaced volume back into the mass balance as a source term at the waterline, so the ball radiates ring waves. `--one-way` sets `two_way = False` to turn this off.
- `--linear` sets `nonlinear = False`, which drops the advective and nonlinear terms.

## `haven_golven.py`

This script is written differently: module-level constants and global state (`u`, `u_prev`, `t`) instead of classes, and the CLI is parsed manually from `sys.argv` (`--save`).
- Arrays are indexed `[y, x]`. Walls are a boolean mask, and reflection (Neumann) comes from the Laplacian only exchanging between water cells (`np.roll` weighted by `water_f`).
- Stability: the CFL limit `C*DT <= 0.707`. `DT` scales with `SPEED`.
- The pyvista surface points use Fortran order (`ravel(order="F")`), and the grid-line indices depend on that ordering.
