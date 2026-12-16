# SPDX-License-Identifier: Apache-2.0
"""Serve the provenance-verified JAX OpenPI model with a reproducible per-episode sampler."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import jax


class SeededPolicy:
    """Reset the pinned OpenPI JAX sampler before its first draw of each episode."""

    def __init__(self, policy, seed: int = 42) -> None:
        if getattr(policy, "_is_pytorch_model", None) is not False or not hasattr(policy, "_rng"):
            raise ValueError("Expected the pinned OpenPI JAX Policy")
        self.policy = policy
        self.reset(seed)
        self.metadata = {**policy.metadata, "supports_episode_seed": True, "initial_seed": seed}

    def reset(self, seed: int) -> None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit inference seed")
        # The pinned create_trained_policy factory exposes no RNG argument.
        # Its JAX infer method splits this key exactly once per sample.
        self.policy._rng = jax.random.key(seed)

    def infer(self, obs: dict) -> dict:
        fields = dict(obs)
        if "am_bench/inference_seed" in fields:
            self.reset(fields.pop("am_bench/inference_seed"))
        return self.policy.infer(fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default-prompt")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    from ambench_learn.policies.pi.serve import load_serving_config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    config, checkpoint = load_serving_config(args.manifest, args.checkpoint)
    model = create_trained_policy(config, checkpoint, default_prompt=args.default_prompt)
    policy = SeededPolicy(model, args.seed)
    policy.metadata.update(
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        checkpoint=str(checkpoint),
    )
    WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
