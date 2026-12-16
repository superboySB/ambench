"""Register AM-Bench's environment IDs when existing Gymnasium clients import ambench."""

from ambench_jax import PROFILES, TASKS
from ambench_jax.env import Environment

__all__ = ["PROFILES", "TASKS", "Environment"]
