from __future__ import annotations

from typing import Callable

Step = Callable[[dict], None]


def run_steps(ctx: dict, steps: list[Step]) -> dict:
    """Run each step in order. Every step reads/writes ctx in place;
    to add a preprocessing or postprocessing stage, write a function
    with this signature and add it to the caller's STEPS list."""
    for step in steps:
        print(f"  -> {step.__name__}")
        step(ctx)
    return ctx
