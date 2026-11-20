"""Experiment configuration loading.

An experiment YAML (input_files/atnv_config/experiments/*.yaml) references a system, a model and a
workload YAML. Paths are relative to input_files/atnv_config/.
"""
import copy
import os
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # /home/jy/art_nouveau
INPUT_DIR = os.path.join(ROOT, "input_files")
OUTPUT_DIR = os.path.join(ROOT, "output_files")
CONFIG_DIR = os.path.join(INPUT_DIR, "atnv_config")
SRC_DIR = os.path.join(ROOT, "src")
SCALESIM_DIR = os.path.join(SRC_DIR, "scalesim")
MQSIM_DIR = os.path.join(SRC_DIR, "mqsim")

KB = 1024
MB = 1024 ** 2
GB = 1024 ** 3

DTYPE_BYTES = {"fp8": 1, "int8": 1, "bf16": 2, "fp16": 2, "fp32": 4}


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _deep_update(base, override):
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


@dataclass
class Experiment:
    name: str
    path: str
    system: Dict[str, Any]
    model: Dict[str, Any]
    workload: Dict[str, Any]
    exp: Dict[str, Any]
    tier1_ratio: float = 0.125
    overrides: Dict[str, Any] = field(default_factory=dict)

    # ----- convenience accessors -----
    @property
    def accel(self):
        return self.system["accelerator"]

    @property
    def memory(self):
        return self.system["memory"]

    @property
    def tier2(self):
        return self.system["memory"]["tier2"]

    @property
    def sim(self):
        return self.exp.get("simulation", {})

    def dtype_bytes(self, kind=None):
        return DTYPE_BYTES[self.accel.get("dtype", "bf16")]

    def output_dir(self, *sub):
        d = os.path.join(OUTPUT_DIR, *sub, self.name)
        os.makedirs(d, exist_ok=True)
        return d

    def input_dir(self, *sub):
        d = os.path.join(INPUT_DIR, *sub, self.name)
        os.makedirs(d, exist_ok=True)
        return d

    def with_tier1_ratio(self, ratio):
        e = copy.deepcopy(self)
        e.tier1_ratio = ratio
        e.name = f"{self.name.split('@')[0]}@t1_{ratio:g}"
        return e

    def clock_hz(self):
        return self.accel["clock_mhz"] * 1e6


def load_experiment(path, overrides=None):
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(CONFIG_DIR, "experiments", path)
    exp = _load_yaml(path)
    if overrides:
        _deep_update(exp, overrides)
    system = _load_yaml(os.path.join(CONFIG_DIR, exp["system"]))
    model = _load_yaml(os.path.join(CONFIG_DIR, exp["model"]))
    workload = _load_yaml(os.path.join(CONFIG_DIR, exp["workload"]))
    _deep_update(system, exp.get("system_overrides"))
    _deep_update(workload, exp.get("workload_overrides"))
    name = exp.get("name") or os.path.splitext(os.path.basename(path))[0]
    return Experiment(name=name, path=path, system=system, model=model, workload=workload, exp=exp,
                      tier1_ratio=float(exp.get("tier1_ratio", 0.125)), overrides=overrides or {})
