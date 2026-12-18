"""The facts of a model as the engine would load it: ``inferssd-server --ssd-model-facts``.

The engine reads the model's GGUF headers the way its load does (the NextN blocks
dropped, the routed experts laid out over their source index) and prints one JSON
object (``llama_ssd_model_facts`` in engine/include/llama-ssd.h). Nothing in the
framework reads a GGUF file or keeps a copy of ggml's types.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from typing import Any, Optional, Protocol, cast

from inferssd.contracts import ContractError
from inferssd.machine.characteristics import (
    COUNT,
    POSITIVE,
    TEXT,
    Check,
    array,
    integer,
    mapping,
    nullable,
    record,
)

VERSION = 1
# Header reads and the routed experts' layout; seconds even for many shards on a cold drive.
TIMEOUT_S = 120.0
UNGATED_ARCHITECTURES = frozenset({"ergo", "nemochonk", "nemotron_h_moe"})


class Completed(Protocol):
    @property
    def returncode(self) -> int: ...
    @property
    def stdout(self) -> str: ...
    @property
    def stderr(self) -> str: ...


Run = Callable[[Sequence[str]], Completed]


def _anything(value: object, field: str) -> None:
    del value, field


def _pair(value: object, field: str) -> None:
    if not isinstance(value, list) or len(value) != 2:
        raise ContractError(f"{field} must be [a layer, a format]")
    for index, item in enumerate(value):
        COUNT(item, f"{field}[{index}]")


ROLE = record({"type": TEXT, "bytes": POSITIVE})
# A missing gate is exported as {"type": "none", "bytes": 0} with no read.
GATE = record({"type": TEXT, "bytes": COUNT})
EXPERTS = record(
    {
        "count": POSITIVE,
        "used": COUNT,
        "latent": POSITIVE,
        "hidden": POSITIVE,
        "formats": array(record({"up": ROLE, "gate": GATE, "down": ROLE}), minimum=1),
        "layers": array(_pair, minimum=1),
        "read_bytes": record({"up": POSITIVE, "gate": COUNT, "down": POSITIVE}),
        "expert_bytes": POSITIVE,
        "expert_read_bytes": POSITIVE,
    }
)
TENSOR = record(
    {
        "name": TEXT,
        "type": TEXT,
        "shape": array(POSITIVE, minimum=1),
        "file": COUNT,
        "offset": COUNT,
        "bytes": COUNT,
    }
)
MODEL: Check = record(
    {
        "version": integer(VERSION),
        "architecture": TEXT,
        "layers": COUNT,
        "files": array(TEXT, minimum=1),
        "metadata": mapping(_anything),
        "tensors": array(TENSOR),
        "experts": nullable(EXPERTS),
    },
    # how many of experts.layers are an MTP head's, loaded only to draft with (0 without; older
    # engines leave it out)
    {"draft_layers": COUNT},
)


def validate(value: object) -> dict[str, Any]:
    """VALUE as the engine's model facts; errors name the offending field."""
    MODEL(value, "model")
    model = cast(dict[str, Any], value)
    if model["version"] != VERSION:
        raise ContractError(f"model.version must be {VERSION}")
    files = len(model["files"])
    for index, tensor in enumerate(model["tensors"]):
        if tensor["file"] >= files:
            raise ContractError(f"model.tensors[{index}].file names no file")
    experts = model["experts"]
    if experts is not None:
        ungated = model["architecture"] in UNGATED_ARCHITECTURES
        if (experts["read_bytes"]["gate"] == 0) != ungated:
            raise ContractError("model.experts.read_bytes.gate disagrees with the architecture")
        for index, fmt in enumerate(experts["formats"]):
            gate = fmt["gate"]
            if (gate["type"] == "none") != ungated or (gate["bytes"] == 0) != ungated:
                raise ContractError(f"model.experts.formats[{index}].gate has an invalid layout")
        for index, (_, format) in enumerate(experts["layers"]):
            if format >= len(experts["formats"]):
                raise ContractError(f"model.experts.layers[{index}] names no format")
    return model


def query(
    binary: str, path: str, run: Run, shards: Sequence[str] = (), head: Optional[str] = None
) -> dict[str, Any]:
    """The facts of the model PATH (a GGUF file or a split model's first shard) from BINARY.

    SHARDS are the model's --shard/--ple values, as the server takes them: the facts name
    the files the engine loads the model from, theirs among them. With HEAD, an MTP head
    the model drafts with (a file path, or "" for a NextN block embedded in the model's
    own shards), they are the facts of the model with the head loaded: its routed layer
    among the experts' and its tensors among the model's."""
    argv = [binary, "--ssd-model-facts", path]
    for shard in shards:
        argv += ["--shard", shard]
    if head is not None:
        argv += ["--spec-type", "draft-mtp"]
        if head:
            argv += ["--spec-draft-model", head]
    try:
        done = run(argv)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise ValueError(f"cannot read the model {path}: {error}") from error
    if done.returncode != 0:
        said = [line for line in done.stderr.splitlines() if line.startswith("error: ")]
        reason = said[-1][len("error: ") :] if said else (done.stderr.strip() or "no reason given")
        raise ValueError(f"the engine cannot read the model {path}: {reason}")
    try:
        return validate(json.loads(done.stdout))
    except ValueError as error:
        raise ValueError(f"the engine's facts of the model {path}: {error}") from error
