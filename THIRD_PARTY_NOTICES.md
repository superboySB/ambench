# Third-party notices

AM-Bench is distributed under the [Apache License 2.0](LICENSE). The three Scorpion URDFs in [assets](source/ambench/ambench_jax/assets/) are from AM-Bench research revision `ca6fdc2`. Their mesh filenames are descriptive references. The loader uses the kinematic and inertial data and builds procedural geometry.

## External dependencies

The main image installs the packages in [jax-requirements.txt](docker/jax-requirements.txt), including [JAX](https://github.com/jax-ml/jax), [Flax](https://github.com/google/flax), [Optax](https://github.com/google-deepmind/optax) and [MuJoCo](https://github.com/google-deepmind/mujoco). Their own licenses apply.

The optional OpenPI workflow uses the [AM-Bench fork](https://github.com/ambench/openpi) of [OpenPI](https://github.com/Physical-Intelligence/openpi), Apache-2.0, pinned at `ext/openpi`. The existing gitlinks to [acados](https://github.com/acados/acados) (BSD-2-Clause) and [Pyroki](https://github.com/ambench/pyroki) (MIT) remain for repository continuity. Neither is installed by the JAX and MuJoCo images.

## Crazyflow

The optional matching-driver launch code in `am` and `serve_archive.sh` is adapted from Crazyflow's `dani-jepa` branch at `e354595`, file `docker/run-matched-driver`.

The MIT License (MIT)
Copyright © 2025 Martin Schuck

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## JEPA objectives

The JAX implementation of displacement prediction and the alignment losses in
`ambench_jax_learn` follows the mathematical formulation and comparison protocol
in [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/3a7036db025ad09b702d9ace633b92fe1ec4b553)
(MIT, Copyright © 2026 Anonymous Authors). See [JEPA.md](JEPA.md) for the
single-task adaptation. No upstream model files or pretrained weights are bundled.

The compact JAX actor follows the shared intent-to-action formulation from
[INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9).
[INTACT.md](INTACT.md) describes the changes to the inputs, predictor, action
chunks and deployment. Training uses local UAQuad demonstrations.
