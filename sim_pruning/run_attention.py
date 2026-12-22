from __future__ import annotations

import argparse
from pathlib import Path

from .attention import MODELS
from .config import RunConfig
from .experiment import run_experiment
from .inputs import add_inputs


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run an attention attribution experiment from the command line."
    )

    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--device", default=RunConfig.device)
    add_inputs(p)
    p.add_argument("--out", type=Path, required=True, help="Run directory")
    p.add_argument("--max-facts", type=int, default=RunConfig.max_facts)

    p.add_argument("--chat", action="store_true")
    p.add_argument("--online", action="store_true", help="Allow checkpoint downloads")
    p.add_argument("--baseline-only", action="store_true")

    p.add_argument("--ig-batch", type=int)
    p.add_argument("--steps", type=int, default=RunConfig.steps)
    p.add_argument("--ig-max-nodes", type=int, default=RunConfig.ig_max_nodes)

    try:
        run_experiment(RunConfig(**vars(p.parse_args())))
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
