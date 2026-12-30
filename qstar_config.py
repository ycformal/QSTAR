"""Shared settings for the QSTAR entry points."""

import json
import math
import os
from pathlib import Path


def load_config(path=None):
    path = Path(path or os.environ.get("QSTAR_CONFIG") or Path(__file__).with_name("config.json"))
    with path.open(encoding="utf-8") as stream:
        settings = json.load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain a JSON object")

    def positive_int(value):
        return type(value) is int and value > 0

    def finite(value):
        return type(value) in (float, int) and math.isfinite(value)

    for key in ("frames_per_iteration", "max_iterations", "layers_per_forward",
                "tam_max_new_tokens", "tam_max_answer_tokens_for_saliency",
                "qa_max_new_tokens"):
        if not positive_int(settings.get(key)):
            raise ValueError(f"{path} requires a positive integer for {key}")
    for key in ("tau", "eps"):
        if not finite(settings.get(key)) or settings[key] <= 0:
            raise ValueError(f"{path} requires a positive, finite {key}")
    layers = settings.get("important_layers")
    if not isinstance(layers, list) or not layers or any(type(i) is not int or i < 0 for i in layers):
        raise ValueError("important_layers must be a nonempty list of nonnegative integers")
    kernel = settings.get("tam_rgf_kernel")
    if kernel is not None and (not positive_int(kernel) or kernel % 2 == 0):
        raise ValueError("tam_rgf_kernel must be a positive odd integer or null")
    for key in ("gpr_length_scale_logspace", "gpr_noise_logspace"):
        grid = settings.get(key)
        if (not isinstance(grid, list) or len(grid) != 3 or not all(map(finite, grid[:2]))
                or not positive_int(grid[2])):
            raise ValueError(f"{key} must be [start_exponent, stop_exponent, count]")
    if type(settings.get("seed")) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(settings.get("subtitle_max_chars")) is not int:
        raise ValueError("subtitle_max_chars must be an integer")
    return settings


CONFIG = load_config()
