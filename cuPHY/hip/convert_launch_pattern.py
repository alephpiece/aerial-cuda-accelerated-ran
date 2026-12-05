#!/usr/bin/env python3
"""Convert nrSim launch-pattern YAML to the cuPHY example test_config schema."""
import argparse
import re
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument("input", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--channel", required=True)
a = p.parse_args()

doc = yaml.safe_load(a.input.read_text())
cell_configs = doc.get("Cell_Configs", [])
num_cells = len(cell_configs)
if not num_cells:
    raise SystemExit(f"{a.input}: missing Cell_Configs")

slots = []

def resolve_tv(name):
    """nrSim schedules FAPI files; component examples consume CUPHY files."""
    match = re.match(r"(TVnr_[0-9]+)_gNB_FAPI_", Path(name).name)
    if not match:
        return name
    candidates = sorted(a.input.parent.glob(f"{match.group(1)}_{a.channel}_gNB_CUPHY_*.h5"))
    if len(candidates) != 1:
        raise SystemExit(f"{a.input}: cannot uniquely map {name} to {a.channel} CUPHY TV")
    return candidates[0].name

for sched in doc.get("SCHED", []):
    files = [None] * num_cells
    for config in sched.get("config", []):
        cell = int(config["cell_index"])
        channels = config.get("channels", [])
        if channels:
            files[cell] = resolve_tv(channels[0])
    active = [f for f in files if f is not None]
    # The channel examples require every emitted slot to contain exactly one
    # entry per configured cell.  nrSim launch patterns also contain idle
    # scheduling slots, which must not be presented as empty channel slots.
    if active:
        if len(active) != num_cells:
            raise SystemExit(
                f"{a.input}: {a.channel} slot has {len(active)} active cells; "
                f"expected {num_cells}"
            )
        slots.append({a.channel: active})

if not slots:
    raise SystemExit(f"{a.input}: no active {a.channel} slots")

out = {"cells": num_cells, "slots": slots}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(yaml.safe_dump(out, sort_keys=False))
