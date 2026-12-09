# -*- coding: utf-8 -*-
"""Evaluate trained policies: deterministic policy, 512 starts with ±1.5 deg random start angles.

    python evaluate.py runs_full/vertical_fixed_ppo_s1 runs_full/horizontal_cvt_ppo_s0
"""
import json
import sys
from pathlib import Path

import torch

from rljump.ppo import Agent, AlgoConfig
from train_full import evaluate


def main():
    for arg in sys.argv[1:]:
        run = Path(arg)
        conf = json.loads((run / "config.json").read_text())
        a = conf["args"]
        ck = torch.load(run / "model.pt", map_location="cuda")
        ag = Agent(ck["obs_dim"], ck["act_dim"], AlgoConfig(**conf["algo"]), "cuda")
        ag.ac.load_state_dict(ck["model"])
        kw = {}
        if a.get("l_rate") is not None:
            kw["l_rate"] = a["l_rate"]
        if a.get("arm_zero30"):
            kw["arm_zero30"] = True
        if a.get("arm_force") is not None:
            kw["arm_force"] = a["arm_force"]
        if a.get("arm_fixed_mm") is not None:
            kw["arm_fixed"] = a["arm_fixed_mm"] / 1000.0
        res, _, _ = evaluate(ag, a["task"], a["robot"], record=False, **kw)
        unit = "hip apex height" if a["task"] == "vertical" else "jump distance"
        print(f"{run.name}: {unit} {res['metric_mean']:.3f} m (mean of 512), fall rate {res['fall_rate']:.2f}")


if __name__ == "__main__":
    main()
