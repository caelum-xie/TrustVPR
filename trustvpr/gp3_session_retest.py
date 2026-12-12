"""Run one independent T4 replicate of GP3 at three dense intervals or 22 ms only."""

import argparse
from pathlib import Path

import torch

from . import gp3_open_loop, gp3_retest

DEFAULT_OUTPUT = Path("results/gp3_session_retest")
LOADS = {f"{period}_ms": period for period in (22, 20, 18)}
SESSIONS = {"T4-A": 0, "T4-B": 2, "T4-C": 4}


FOCUS = {"T4-D": 1, "T4-E": 3, "T4-F": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=SESSIONS | FOCUS, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--thresholds", type=Path, default=gp3_retest.DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        parser.error("An NVIDIA T4 is required to run this replicate.")
    label = args.session
    args.rounds = gp3_open_loop.ROUNDS
    args.output = args.output / label
    loads = {"22_ms": 22} if label in FOCUS else LOADS
    gp3_open_loop.evaluate(args, loads=loads, schedule_offset=(SESSIONS | FOCUS)[label])


if __name__ == "__main__":
    main()
