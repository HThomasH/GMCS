"""Reproducible runs with a durable checkpoint after each complete generation."""

import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from gmcs.erl.checkpoint import State, restore, save
from gmcs.erl.collection import Policy
from gmcs.erl.config import load_settings
from gmcs.erl.opponents import fixed_pool
from gmcs.erl.trainer import advance, start
from gmcs.provenance import archive_source, environment
from gmcs.training import Task


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


def _implementation() -> str:
    digest = sha256()
    directory = Path(__file__).parent
    sources = [directory.parent / name for name in ("training.py", "policies.py", "yaml_io.py")]
    for path in [*sources, *sorted(directory.glob("*.py"))]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(
    config: Path, output: Path, task: Task, references: Mapping[str, Policy],
    *, resume: bool = False, until: int | None = None, device: str | None = None,
) -> State:
    """Run through an inclusive generation, keeping the planned final test fixed."""
    settings = load_settings(config)
    if device is not None:
        settings = replace(settings, device=device)
    return run_loop(
        output, settings, fixed_pool(references), resume=resume, until=until,
        metadata={"task": task.name, "inputs": task.inputs, "actions": task.actions},
        inputs={"config.yaml": config}, initial=partial(start, task, settings),
        restore_state=partial(restore, task=task), step=partial(advance, settings, task),
    )


def run_loop(
    output, settings, fixed, *, resume, until, metadata, inputs, initial, restore_state, step,
) -> State:
    """Archive inputs and commit one complete generation at a time."""
    stop = settings.generations if until is None else until
    if type(stop) is not int or not 1 <= stop <= settings.generations:
        raise ValueError("Invalid stopping generation")
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use device: cpu")
    protocol = {
        "version": 1, "settings": asdict(settings), **metadata,
        "references": sorted(fixed),
        "implementation": _implementation(), "environment": environment("torch"),
        "torch_threads": torch.get_num_threads(),
        "torch_build": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if settings.device == "cuda" else None,
    }
    manifest = output / "manifest.json"
    if resume:
        if json.loads(manifest.read_text(encoding="utf-8"))["protocol"] != protocol:
            raise ValueError("Cannot resume with different settings, task, code or runtime")
        latest = max(output.glob("generation-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
        state = restore_state(latest, protocol, settings)
        if state.generation > stop:
            raise ValueError("Checkpoint is beyond the requested stopping generation")
    else:
        state = initial()
        output.mkdir(parents=True, exist_ok=False)
        for name, path in inputs.items():
            (output / name).write_bytes(path.read_bytes())
        _write(manifest, {"protocol": protocol, "source": archive_source(output)})
        save(output / "generation-0.pt", state, protocol)
    while state.generation < stop:
        state, metrics = step(fixed, state)
        path = output / f"generation-{state.generation}"
        _write(path.with_suffix(".json"), metrics)
        # Publishing the checkpoint commits the generation. Resume replaces orphan metrics.
        save(path.with_suffix(".pt"), state, protocol)
    return state
