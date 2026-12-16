# AM-Bench contributor notes

This branch uses JAX for learning and native MuJoCo for evaluation. Use Docker through `./am`. Keep Python packages, CUDA user libraries and rendering dependencies in the images. Put run data and temporary files under the checkout's ignored `outputs/` on a data volume. Check the storage location of Docker before building large images.

## Start here

1. Read [README.md](README.md) and [CODING_STYLE.md](CODING_STYLE.md).
2. Read the nearest implementation and its tests.
3. Consult the local [tasks](source/ambench/ambench_jax/tasks/README.md), [robots and controllers](source/ambench/ambench_jax/assets/README.md) and [policy workflows](source/ambench_learn/ambench_jax_learn/README.md). The public [contributor guides](https://ambench.github.io/docs/extend/) and [workflows](https://ambench.github.io/docs/workflows/) describe the upstream benchmark.

Inspect the working tree and preserve other people's edits. Prefer targeted changes. Use `rg` and read independent files in parallel when practical.

## Public boundary

- Keep the 12 task families and 106 IDs listed by `./am list`. Treat benchmark changes as deliberate protocol revisions. The regression test checks the IDs against research revision `ca6fdc2`.
- The native environment and the registered Gymnasium wrapper share one physics and success implementation. Keep the terminal state accessible until reset. Respect the 120 Hz action boundary and documented coordinate frames.
- Keep scene sampling, expert commands, task observations, and terminal and subtask criteria under `source/ambench/ambench_jax/tasks/`. Keep updates to target poses separate from measured object state. Verify real contact trajectories, including failed episodes.
- Define morphology, actuators, controllers and kinematics in their own modules under `source/ambench/ambench_jax/`. Keep runtime robot descriptions in its `assets/` directory. Document geometry, units, inertia corrections, coordinate transforms, and source revisions.
- Review camera and image-processing changes for calibration, supported modes and dataset compatibility. Keep visual randomization independent of physical randomization.
- Use `recording.py` for demo capture, `tracking/` for telemetry and `ambench_jax_learn` for learning, formats and services. Keep data collection and replay outside the environment. The separate `ambench_learn.policies.pi` entrypoints have provenance checks. Avoid formatting or changing verified archived sources in place.
- Keep learning code free of privileged task state unless explicitly labeled. Report scripted, imitation and closed-loop results separately. Reserve independent seeds for final tests.

## Validation

Inspect GPU memory and processes with `nvidia-smi` before substantial GPU workloads. Allocate only authorized free devices. Isolate runs with `./am --gpu N`, spread heavy jobs when possible, and avoid overlapping them on a single device. Monitor memory pressure. Prefer headless CPU smoke checks for routine work.

Use the smallest relevant checks first. Build once with `./am build`.

```bash
./am list
./am eval --steps 8
./am test -q
./am matrix --steps 8
./am python -m ruff check --no-cache source
./am python -m ruff format --check --no-cache source
```

Follow changes to control or tasks with complete seeded trials. Verify replay for data changes and a bounded train/inference round trip for policy changes. Report which checks were run, their scope and failures, including unavailable GPU, GUI, device or dataset checks.

## Review and hygiene

- Ask before modifying submodules, importing large assets or converting asset formats, starting lengthy training or expensive downloads, destructive cleanup or broad refactors, unless the user already authorized that work. Review each dependency in `ext/` separately.
- Keep datasets, checkpoints, output logs, videos, generated experiment artifacts and machine-specific settings out of commits. Git LFS is disabled. Do not revert unrelated work.
- Avoid hard-coded absolute paths, unnecessary wrappers, layered shell presets and speculative abstractions. Prefer typed functions, clear names and explicit command options.
- Do not replace stable modules without a concrete need. Preserve licensing and attribution.
