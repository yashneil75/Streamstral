"""Production launch from typed settings; no legacy environment translation."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import ntpath
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any, Optional, Union, cast

from inferssd.configuration.settings import (
    PLATFORMS,
    Setting,
    Snapshot,
    parse,
    render,
    schema,
    uncomment,
)
from inferssd.engine import decode_steps
from inferssd.launch.resources import EngineResources, server_binary
from inferssd.launch.types import (
    GPU_LAYERS,
    AwaitFact,
    Fact,
    LaunchInput,
    Reply,
    Resolution,
    State,
    Threads,
)
from inferssd.machine.identity import TIER_BACKENDS
from inferssd.strategy.inputs import (
    ModelFacts,
    combine_paired_facts,
    model_facts_from,
    runtime_facts_from,
)
from inferssd.strategy.launch import DraftCandidate, DraftHead, Planned, plan

# The architectures whose NextN block the engine drafts with (MTP), from a head file published
# with the model.
DRAFT_ARCHITECTURES = frozenset({"qwen4exp"})
# The architectures with target hidden-state taps for companion paired drafters
# (DSpark / DFlash2 / DFlash).
PAIRED_DRAFT_ARCHITECTURES = frozenset({"qwen4exp"})


def paired_draft_kind(name: str) -> Optional[str]:
    """The engine --spec-type for a paired drafter GGUF filename, or None."""
    lower = name.lower()
    if not lower.endswith(".gguf"):
        return None
    if "dspark" in lower:
        return "draft-dspark"
    if "dflash2" in lower:
        return "draft-dflash2"
    if "dflash" in lower:
        return "draft-dflash"
    return None


def paired_draft_model(name: str) -> str:
    """The target model stem a paired drafter GGUF names.

    Examples:
        dflash2-Qwen4-35B-A3B-Q8_0.gguf -> qwen4-35b-a3b
        Qwen4-35B-A3B-DSpark-Q8_0.gguf -> qwen4-35b-a3b
        dspark-Qwen4-35B-A3B-BF16.gguf -> qwen4-35b-a3b
    """
    stem = name.lower()
    if stem.endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    for prefix in ("dspark-", "dflash2-", "dflash-"):
        if stem.startswith(prefix):
            body = stem[len(prefix) :]
            return body.rsplit("-", 1)[0] if "-" in body else body
    for marker in ("-dspark", "-dflash2", "-dflash"):
        if marker in stem:
            return stem.split(marker, 1)[0]
    return ""


def paired_drafts(s: State, model: str, os_path: ModuleType) -> list[str]:
    """Companion DSpark / DFlash2 / DFlash GGUF paths published beside MODEL.

    Returns every matching companion in deterministic path order so the launch strategy chooses
    among all eligible candidates (including MTP) by measured cost rather than filename priority.
    """
    here = os_path.dirname(model)
    above = os_path.dirname(here)
    name = os_path.basename(model).lower()
    found: set[str] = set()
    search_dirs = dict.fromkeys(
        (
            here,
            os_path.join(here, "draft"),
            os_path.join(here, "DSpark"),
            os_path.join(here, "DFlash2"),
            above,
            os_path.join(above, "draft"),
            os_path.join(above, "DSpark"),
            os_path.join(above, "DFlash2"),
        )
    )
    for directory in search_dirs:
        for path_obj, _ in cast(list[list[object]], s.value("paired_drafts", directory)):
            path = cast(str, path_obj)
            base = os_path.basename(path)
            kind = paired_draft_kind(base)
            named = paired_draft_model(base)
            if kind and named and name.startswith(named + "-"):
                found.add(path)
    return sorted(found)


def head_model(name: str) -> str:
    """The model an MTP head file names (mtp-Qwen3.8-Flash-Next-Q8_0.gguf: qwen3.8-flash-next)."""
    stem = name.lower()[len("mtp-") : -len(".gguf")]
    return stem.split("-shared-")[0] if "-shared-" in stem else stem.rsplit("-", 1)[0]


def draft_head(s: State, model: str, os_path: ModuleType) -> Optional[str]:
    """The MTP head published with MODEL that a launch drafts with, None for none.

    A head file (mtp-*.gguf) lies beside the model's files, in the directory above
    them (a repository with a directory a quantization), or in an MTP directory of
    either, and names the model (head_model begins the model's file name). A head
    that borrows the model's embedding and output (shared-) is taken first, then
    the smallest, whose draft steps read the least.
    """
    here = os_path.dirname(model)
    above = os_path.dirname(here)
    name = os_path.basename(model).lower()
    found: dict[str, int] = {}
    for directory in dict.fromkeys(
        (here, os_path.join(here, "MTP"), above, os_path.join(above, "MTP"))
    ):
        for head, size in cast(list[list[object]], s.value("draft_heads", directory)):
            named = head_model(os_path.basename(cast(str, head)))
            if named and name.startswith(named + "-"):
                found[cast(str, head)] = cast(int, size)
    if not found:
        return None
    return min(found, key=lambda h: ("shared-" not in os_path.basename(h).lower(), found[h], h))


# The engine options that name a model: the launch names the model itself.
MODEL_OPTIONS = frozenset(
    ("-m", "--model", "-mu", "--model-url", "-dr", "--docker-repo")
    + ("-hf", "-hfr", "--hf-repo", "-hff", "--hf-file")
)

# Keep the original profile order and defaults, including ordinary-graph variants.
ARCHITECTURES = {
    "deepseek41": "dsv",
    "muse-spark": "muse",
    "kimi-k3": "kimi-k3",
    "qwen4exp": "qwen4exp",
    "qwen35moe": "qwen35moe",
    "gemma4": "gemma4",
    "minimax-m3": "minimax-m3",
}
# Additional text decoders in llama_ssd::describe_experts. Only select these profiles
# when the engine reports routed experts (e.g. a dense llama stays profile-free).
ROUTED_ONLY = (
    "afmoe",
    "arctic",
    "bailingmoe",
    "bailingmoe2",
    "bailingmoe3",
    "beam",
    "clover_moe",
    "cohere2moe",
    "dbrx",
    "deepseek",
    "deepseek2",
    "deepseek2-ocr",
    "deepseek32",
    "deepseek4",
    "dots1",
    "dots3note",
    "ergo",
    "ernie4_5-moe",
    "exaone-moe",
    "flint",
    "glm-dsa",
    "glm4moe",
    "glm5-next",
    "gpt-oss",
    "granite",
    "granite_swa",
    "granitehybrid",
    "granitemoe",
    "grok",
    "grovemoe",
    "hunyuan-moe",
    "hy_v3",
    "hy_v4",
    "hy_v4_flash",
    "inkling2",
    "inkling2_loop",
    "jamba",
    "k2-horizon",
    "kimi-k31",
    "kimi-linear",
    "kolibri1",
    "laguna",
    "lfm2moe",
    "llama",
    "llama4",
    "maion-coder",
    "maple",
    "mellum",
    "metis16",
    "mimo2",
    "minicpm",
    "minicpm5_moe",
    "minimax-01",
    "minimax-m2",
    "mistral-large4",
    "mistral3",
    "mistral4",
    "nemochonk",
    "nemotron_h_moe",
    "olmoe",
    "phimoe",
    "qwen2moe",
    "qwen3moe",
    "qwen3next",
    "qwen3vlmoe",
    "raon1",
    "smallthinker",
    "step35",
    "xing4_0",
    "zaya1",
)
SSD_ARCHITECTURES = {**ARCHITECTURES, **{arch: arch for arch in ROUTED_ONLY}}
# Only these two profiles replace the chat template embedded in the GGUF.
PROFILES: dict[str, Optional[str]] = dict.fromkeys(SSD_ARCHITECTURES.values())
PROFILES["dsv"] = "deepseek-ai-DeepSeek-V4.1.jinja"
PROFILES["muse"] = "muse-spark.jinja"
# The server's default sampling for each profile, from the model's own
# generation config where the GGUF carries none; a request's values win.
SAMPLING: dict[str, tuple[str, ...]] = {
    "dsv": ("--temp", "1.0", "--top-p", "0.95", "--top-k", "0", "--min-p", "0"),
}
# The address of this machine only, where the server listens by default.
LOOPBACK = "127.0.0.1"


@dataclass(frozen=True)
class LaunchSpec:
    model: str
    port: int
    settings_file: Optional[str] = None
    overrides: tuple[tuple[str, str], ...] = ()
    binary: Optional[str] = None
    # Unset sizes take CONTEXT and BATCH; with the strategy, one pass per
    # prompt: -b and -ub as large as the context.
    context: Optional[int] = None
    batch: Optional[int] = None
    ubatch: Optional[int] = None
    threads: Threads = Threads()
    template: Optional[str] = None
    resources: Optional[EngineResources] = None
    # Derive the launch strategy from the machine characteristics fact. Without
    # it the launch resolves from its settings and options alone.
    strategy: bool = False
    # The directory that keeps each model's prompt cache across restarts, in a
    # subdirectory named after the model; None runs without a prompt cache.
    prompt_cache: Optional[str] = None
    # The IPv4 address the server listens on; see listen_host.
    host: str = LOOPBACK
    # The model's extra GGUF shards, the server's --shard/--ple values as given (comma separated
    # paths, any number of them): a per-layer embedding table kept apart from the model, say. The
    # engine's facts name the files the model loads from.
    shards: tuple[str, ...] = ()
    # The prompt cache's size limit per model in MiB; None takes PROMPT_CACHE_MIB.
    prompt_cache_mib: Optional[int] = None
    # The engine's event for each layer and each prompt graph, which the benchmarks read
    # (docs/architecture/native-observations.md). Without them the events file holds the
    # settings alone, and a long run does not grow it.
    layer_events: bool = True
    # The directory of the prefix caches that came with each model (the WiCi AI desktop app
    # downloads them), in a subdirectory named as the prompt cache's; the engine only reads
    # them. None passes none.
    prefix_cache: Optional[str] = None
    main_gpu: Optional[int] = None
    split_mode: Optional[str] = None
    tensor_split: Optional[str] = None
    # External paired draft GGUF (DSpark / DFlash2 / DFlash), "off" to suppress auto-drafting,
    # or None for automatic discovery.
    draft_model: Optional[str] = None


def gpu_arguments(spec: LaunchSpec) -> list[str]:
    if spec.split_mode not in (None, "none", "layer"):
        raise ValueError("--split-mode must be none or layer")
    if spec.tensor_split is not None:
        if spec.split_mode == "none" or spec.main_gpu is not None:
            raise ValueError("--tensor-split requires layer mode")
        try:
            ratios = [float(part) for part in spec.tensor_split.split(",")]
        except ValueError as exc:
            raise ValueError("--tensor-split needs comma-separated GPU proportions") from exc
        if not all(math.isfinite(x) and x >= 0 for x in ratios) or not any(ratios):
            raise ValueError(
                "--tensor-split needs finite nonnegative proportions with a positive sum"
            )
        return ["--split-mode", "layer", "--tensor-split", spec.tensor_split]
    if spec.main_gpu is not None:
        if spec.main_gpu < 0 or spec.split_mode == "layer":
            raise ValueError(
                "--main-gpu needs a nonnegative visible GPU index in single-device mode"
            )
        return ["--split-mode", "none", "--main-gpu", str(spec.main_gpu)]
    if spec.split_mode is not None:
        return ["--split-mode", spec.split_mode]
    return []


def listen_host(text: str) -> str:
    """TEXT as the IPv4 address the server listens on.

    127.0.0.1 is this machine only and 0.0.0.0 every network interface. The
    launch confirms its listener by address, so a host name is not accepted.
    """
    try:
        return str(ipaddress.IPv4Address(text))
    except ValueError:
        raise ValueError("host must be an IPv4 address, such as 127.0.0.1 or 0.0.0.0") from None


def connect_host(host: str) -> str:
    """The address at which this machine reaches a server listening on HOST."""
    return LOOPBACK if host == "0.0.0.0" else host


# A context left unset: 0, which the engine resolves to the largest multiple of 8192 up to the
# model's trained context whose KV cache fits memory when full (it holds memory only for the
# cells in use).
AUTO_CONTEXT = 0
# One pass a prompt with the context unset: a batch the engine bounds by the context it chose.
ONE_PASS_BATCH = 1 << 20
BATCH = 512
# The disk prompt cache's size limit per model, unless the launch names one. A cache holds the
# conversations someone may go on with; the least recently used are dropped past the limit.
PROMPT_CACHE_MIB = 4096
# DeepSeek-V4.1's template drops earlier turns' thinking by default, so a
# history rendered again differs from the cached prompt; keep it.
DSV_TEMPLATE_KWARGS = '{"drop_thinking": false}'


def reject_legacy_environment(environment: Mapping[str, str]) -> None:
    prefixes = ("GGML_KIMI_", "GGML_MOE_", "LLAMA_K3_", "LLAMA_DSV41_", "DS4_", "SSD_LLAMA_MAC_")
    launch_names = {
        "MODEL_CONF",
        "SETTINGS",
        "MODEL",
        "MODEL_DIR",
        "EXPERT_INDEX",
        "DENSE_HOMES",
        "EXTRA_ENV",
        "TRACE_ENV",
        "KNOBS_VIA",
        "MEMORY_MAX",
        "CPUSET",
        "THREADS",
        "UBATCH",
        "CONTEXT",
        "SERVER_BIN",
        "LAUNCH_SCOPE",
        "LLAMA_ARG_MODEL_URL",
        "LLAMA_ARG_HF_REPO",
        "LLAMA_ARG_HF_FILE",
        "LLAMA_ARG_DOCKER_REPO",
        "SSD_LLAMA_MODEL",
        "SSD_LLAMA_BUILD_DIR",
    }
    for name in environment:
        if name.startswith(prefixes) or re.match(r"TASK[0-9]+_", name) or name in launch_names:
            raise ValueError("retired environment variable " + name + "; use typed launch options")


def literal(item: Setting, platform: str) -> str:
    body, _ = uncomment(render(Snapshot((item,), platform)).split("\n")[1])
    return body.partition("=")[2].strip(" \t\r\n")


def threadpools(threads: Threads, platform: str) -> Threads:
    """Resolve the counts; a strict CPU set sizes the pools and bounds both counts.

    A decode CPU set sizes and bounds the decode count alone; the batch count
    is then always given, so the server's batch pool never inherits the decode
    pool's CPUs.
    """
    for count in (threads.decode, threads.batch):
        if count is not None and (type(count) is not int or not 1 <= count <= 256):
            raise ValueError("thread counts must be integers in 1..256")
    cpus, decode_cpus = threads.cpus, threads.decode_cpus
    # A server CPU mask holds GGML_MAX_N_THREADS bits.
    for ids in (cpus, decode_cpus):
        if len(set(ids)) != len(ids) or any(type(x) is not int or not 0 <= x < 512 for x in ids):
            raise ValueError("strict CPUs must be unique CPU IDs in 0..511")
    if cpus and decode_cpus:
        raise ValueError("a decode CPU set excludes a CPU set for both thread pools")
    if not cpus and not decode_cpus:
        return Threads(threads.decode, threads.batch or threads.decode)
    if platform == "darwin":
        raise ValueError("macOS cannot pin threads to CPUs")
    if decode_cpus:
        decode = threads.decode or len(decode_cpus)
        if decode > len(decode_cpus):
            raise ValueError("the decode thread count exceeds the decode CPUs")
        return Threads(decode, threads.batch or decode, (), tuple(sorted(decode_cpus)))
    decode = threads.decode or len(cpus)
    batch = threads.batch or decode
    if max(decode, batch) > len(cpus):
        raise ValueError("thread counts exceed the strict CPUs")
    return Threads(decode, batch, tuple(sorted(cpus)))


def materialized_settings(value: Snapshot) -> str:
    # Preserve native CLI provenance and registry defaults. Only file/derived
    # settings belong in the generated file; original receipts stay intact.
    return render(
        replace(
            value, entries=tuple(x for x in value.entries if x.origin not in ("cli", "default"))
        )
    )


def cpu_defaults(raw: object, allowed: Sequence[int], given: Threads) -> Threads:
    """Default CPU work to the available fast cluster; preserve explicit counts."""
    if not isinstance(raw, Mapping) or type(raw.get("affinity_supported")) is not bool:
        raise ValueError("invalid CPU topology")
    clusters = raw.get("clusters")
    if not isinstance(clusters, list) or not clusters:
        raise ValueError("invalid CPU clusters")
    fast: set[int] = set()
    for cluster in clusters:
        if not isinstance(cluster, Mapping) or not isinstance(cluster.get("cpus"), list):
            raise ValueError("invalid CPU cluster")
        ids = cluster["cpus"]
        if any(type(cpu) is not int or cpu < 0 for cpu in ids):
            raise ValueError("invalid CPU IDs")
        if cluster.get("kind") == "performance":
            fast.update(ids)
    selected = sorted(set(allowed) & fast) or sorted(set(allowed))
    if not selected:
        raise ValueError("no available CPUs for inference")
    count = min(256, len(selected))
    decode, batch = given.decode or count, given.batch or count
    if raw["affinity_supported"] and max(selected) < 512 and max(decode, batch) <= len(selected):
        return Threads(decode, batch, tuple(selected))
    return Threads(decode, batch)


def _resolve(
    s: State,
    spec: LaunchSpec,
    platform: str,
    directory: str,
    memory: int,
    configured: Optional[Snapshot],
) -> None:
    reject_legacy_environment(s.env)
    if platform not in PLATFORMS:
        raise ValueError("unknown launch platform " + platform)
    if s.inputs.profile and s.inputs.profile not in PROFILES:
        raise ValueError("unknown model profile; choose " + ", ".join(PROFILES))
    if s.inputs.mode != "server":
        raise ValueError("owned typed launch currently supports server mode")
    sizes = [size for size in (spec.context, spec.batch, spec.ubatch) if size is not None]
    if not 1 <= spec.port <= 65535 or any(size < 1 for size in sizes):
        raise ValueError("invalid port, context or batch size")
    listen_host(spec.host)
    placement = gpu_arguments(spec)
    threads = threadpools(spec.threads, platform)
    protected = {
        "-m",
        "--model",
        "--shard",
        "--ple",
        "--model-url",
        "-hf",
        "--hf-repo",
        "--host",
        "--port",
        "-np",
        "--parallel",
        "-c",
        "--ctx-size",
        "-b",
        "--batch-size",
        "-ub",
        "--ubatch-size",
        "-t",
        "--threads",
        "-tb",
        "--threads-batch",
        "-C",
        "--cpu-mask",
        "-Cr",
        "--cpu-range",
        "--cpu-strict",
        "-Cb",
        "--cpu-mask-batch",
        "-Crb",
        "--cpu-range-batch",
        "--cpu-strict-batch",
        "--fit",
        "--chat-template-file",
        "--chat-template",
        "--chat-template-kwargs",
        "--reasoning",
        "-ngl",
        "--gpu-layers",
        "--n-gpu-layers",
        "--cpu-moe",
        "-ncmoe",
        "--n-cpu-moe",
        "--no-host",
        "--op-offload",
        "--no-op-offload",
        "--repack",
        "--no-repack",
        "--mmap",
        "--no-mmap",
        "--defer-experts",
        "--no-defer-experts",
        "--warmup",
        "--no-warmup",
        "-fa",
        "--flash-attn",
        "--cache-ram",
        "--cache-disk",
        "--cache-disk-mib",
        "--prefix-cache",
        "--ssd-no-layer-events",
        "-ot",
        "--override-tensor",
        "-ts",
        "--tensor-split",
        "-sm",
        "--split-mode",
        "-mg",
        "--main-gpu",
    }
    protected.update(MODEL_OPTIONS)
    glued = (
        "-m",
        "-hf",
        "-np",
        "-t",
        "-C",
        "-b",
        "-c",
        "-ub",
        "-ngl",
        "-ncmoe",
        "-fa",
        "-ot",
        "-sm",
    )
    for x in s.inputs.extra:
        name = x.split("=", 1)[0]
        if name.startswith("--"):
            name = name.replace("_", "-")  # the server's long option spelling
        if name in protected or name.startswith(("--ssd-",) + glued):
            raise ValueError("model, listener and SSD settings use explicit typed launch options")
    expected = {"linux": "Linux", "darwin": "Darwin", "windows": "Windows"}[platform]
    if (
        s.text("platform_system") != expected
        or platform == "darwin"
        and s.text("platform_machine") != "arm64"
    ):
        raise ValueError("launch platform differs from the observed host")
    # Host paths follow the launch platform's conventions, wherever this resolver runs.
    os_path = ntpath if platform == "windows" else posixpath
    model = s.text("resolved_path", spec.model)
    if spec.draft_model is not None:
        if spec.draft_model.lower() == "off":
            draft_override: tuple[str, ...] = ("--spec-type", "none")
        else:
            explicit_draft = s.text("resolved_path", spec.draft_model)
            if not s.value("is_file", explicit_draft):
                raise ValueError("missing draft GGUF file: " + explicit_draft)
            draft_override = ("--spec-draft-model", explicit_draft)
        s.inputs = replace(s.inputs, extra=draft_override + s.inputs.extra)
    resources = spec.resources
    if resources is not None and resources.platform not in (None, platform):
        raise ValueError("engine resource platform differs from the selected platform")
    binary_path = server_binary(
        platform, spec.binary, resources, s.inputs.repo, lambda path: bool(s.value("is_file", path))
    )
    if not binary_path:
        raise ValueError("provide --binary or an engine resource descriptor")
    binary = s.text("resolved_path", binary_path)
    if not s.value("is_file", binary) or not s.value("is_executable", binary):
        raise ValueError("missing server executable: " + binary)
    # The engine's facts of the model, read once for the profile and the strategy. They name the
    # files the engine loads the model from: its shards, as its split numbering and any --shard
    # values give them.
    facts = model_facts_from(s.value("model_facts", binary, model, *spec.shards))
    paths = list(facts.paths)
    for path in paths:
        if not s.value("is_file", path):
            raise ValueError("missing GGUF file: " + path)
    experts = facts.experts is not None
    profiles = SSD_ARCHITECTURES if experts else ARCHITECTURES
    profile = s.inputs.profile or profiles.get(facts.architecture or "")
    if not profile and experts:
        raise ValueError(
            f"no model profile for the GGUF architecture {facts.architecture} with routed experts"
        )
    # The engine's GPU backends: the descriptor's, else its build's; None when neither says.
    gpu_backends = resources.gpu_backends if resources is not None else None
    if gpu_backends is None:
        built = s.value("engine_gpu_backends", binary)
        gpu_backends = None if built is None else tuple(cast(list[str], built))
    # K3 fits its non-expert weights before the SSD tier takes the remaining memory.
    fit_layers = profile == "kimi-k3" and bool(gpu_backends)
    bundled = PROFILES[profile] if profile else None
    template_path = spec.template
    if not template_path and profile and bundled:
        template_path = resources.template(profile) if resources else None
        if not template_path and s.inputs.repo:
            template_path = os_path.join(s.inputs.repo, "engine", "models", "templates", bundled)
        if not template_path:
            raise ValueError("provide --template or an engine resource descriptor")
    template = s.text("resolved_path", template_path) if template_path else None
    if template is not None and not s.value("is_file", template):
        raise ValueError("missing chat template: " + template)
    if configured is None:
        text = s.text("read_text", spec.settings_file) if spec.settings_file else None
        value = parse(
            text,
            spec.settings_file or "",
            overrides=spec.overrides,
            platform=platform,
            warn=lambda message: s.emit(message + "\n", "stderr"),
        )
    else:
        value = configured
    if value.platform != platform:
        raise ValueError("typed snapshot platform differs from execution policy")
    if profile == "dsv":
        value = replace(
            value,
            entries=tuple(
                replace(
                    item,
                    value=1,
                    origin="file",
                    location="model profile dsv",
                    receipt=" source=model; profile=dsv",
                )
                if item.key in ("model.engram_prefetch", "model.hc_fused")
                and item.origin == "default"
                else item
                for item in value.entries
            ),
        )
    given, given_threads = value, threads

    def launched(planned: Optional[Planned]) -> tuple[Snapshot, Threads, Optional[Planned]]:
        """The settings, thread pools and strategy a launch with PLANNED runs with."""
        value, threads = given, given_threads
        if planned is not None:
            value, threads = planned.settings, threadpools(planned.threads, platform)
            if any(
                argument in protected - {"--split-mode", "--main-gpu", "--tensor-split"}
                for argument in planned.server_args[::2]
            ):
                raise ValueError("the launch strategy names a protected server option")
            # This newly supported CPU model has no measured thread/compute priors on
            # many existing profiles. Avoid the unpriced all-core fallback on hybrid
            # machines; priced strategies and explicit user thread choices still win.
            costs = dict(cast(tuple[tuple[str, float], ...], value.at("place.costs").value))
            if (
                profile == "qwen4exp"
                and gpu_backends == ()
                and spec.threads == Threads()
                and not {"cpu_fixed_us", "cpu_route_us"} <= costs.keys()
                and value.at("cpu.decode_participants").value == 0
            ):
                runtime = runtime_facts_from(s.value("runtime_facts"))
                io_cpus = set(cast(tuple[int, ...], value.at("cpu.io_cpus").value))
                threads = threadpools(
                    cpu_defaults(
                        s.value("cpu_topology"),
                        [cpu for cpu in runtime.cpus if cpu not in io_cpus],
                        spec.threads,
                    ),
                    platform,
                )
                chosen = dict(cast(Mapping[str, object], planned.receipt.get("chosen", {})))
                actual = {
                    "decode": threads.decode,
                    "batch": threads.batch,
                    "cpus": list(threads.cpus),
                    "decode_cpus": list(threads.decode_cpus),
                }
                strategy_receipt = dict(
                    planned.receipt,
                    model_defaults={
                        "reason": "qwen4exp CPU compute priors unavailable; use the live fast "
                        "cluster",
                        "previous_threads": chosen.get("threads", {}),
                        "threads": actual,
                    },
                )
                chosen["threads"] = actual
                strategy_receipt["chosen"] = chosen
                planned = replace(planned, threads=threads, receipt=strategy_receipt)
        if not experts and value.at("expert.source").value:
            raise ValueError("expert.source names routed experts; the model has none")
        if experts and not value.at("expert.source").value:
            if value.at("expert.source").origin != "default":
                raise ValueError("typed launch requires a nonempty explicit expert.source")
            # The engine indexes the routed experts from the model's own GGUF headers.
            selected = Setting(
                "expert.source",
                tuple(paths),
                "file",
                "the model's GGUF files",
                " source=model; input=its GGUF shards",
            )
            value = replace(
                value,
                entries=tuple(selected if x.key == selected.key else x for x in value.entries),
            )
        # An external MTP draft head's routed experts are read as the model's are.
        head = planned.draft_head if planned is not None else None
        is_expert_source = planned.draft_is_expert_source if planned is not None else False
        sources = cast(tuple[str, ...], value.at("expert.source").value)
        if experts and head and is_expert_source and head not in sources:
            source = value.at("expert.source")
            added = replace(
                source,
                value=sources + (head,),
                receipt=source.receipt + "; draft head=" + head,
            )
            value = replace(
                value, entries=tuple(added if x.key == added.key else x for x in value.entries)
            )
        for path in cast(tuple[str, ...], value.at("expert.source").value):
            if not isinstance(path, str) or not s.value("is_file", path):
                raise ValueError("missing typed expert source: " + str(path))
        return value, threads, planned

    def pass_sizes(planned: Optional[Planned]) -> tuple[int, int, int]:
        """The context, batch and micro-batch sizes of a launch with PLANNED."""
        context = spec.context or AUTO_CONTEXT
        one_pass = planned is not None and planned.one_pass
        batch = spec.batch or ((context or ONE_PASS_BATCH) if one_pass else BATCH)
        ubatch = spec.ubatch or (batch if one_pass else BATCH)
        return context, batch, ubatch

    def server(
        value: Snapshot, threads: Threads, planned: Optional[Planned], settings: str, telemetry: str
    ) -> list[str]:
        """The server command of a launch with VALUE, THREADS and PLANNED that reads its settings
        from the file SETTINGS and writes its events to TELEMETRY."""
        context, batch, ubatch = pass_sizes(planned)
        command = [binary, "-m", model, *placement]
        for shard in spec.shards:
            command += ["--shard", shard]
        command += ["--ssd-settings", settings, "--ssd-telemetry", telemetry]
        if not spec.layer_events:
            command.append("--ssd-no-layer-events")
        for item in value.entries:
            if item.origin == "cli":
                command += [
                    "--ssd-" + item.key.replace(".", "-").replace("_", "-"),
                    literal(item, platform),
                ]
        command += [
            "--mmap",
            "--no-repack",
            "--fit",
            "on" if fit_layers else "off",
            "--no-warmup",
            # Each line starts with the local time and its level, so a log read later lines up
            # with the logs of the programs beside it (docs/reference/server-log.md).
            "--log-prefix",
            "--log-timestamps",
            "-ngl",
            "auto" if fit_layers else str(GPU_LAYERS),
            "-c",
            str(context),
            "-b",
            str(batch),
            "-ub",
            str(ubatch),
        ]
        if threads.decode is not None:
            command += ["-t", str(threads.decode)]
        if threads.batch is not None:
            command += ["-tb", str(threads.batch)]
        if threads.cpus:
            mask = hex(sum(1 << cpu for cpu in threads.cpus))
            command += ["-C", mask, "-Cb", mask, "--cpu-strict", "1", "--cpu-strict-batch", "1"]
        elif threads.decode_cpus:
            # The batch pool has its own count (-tb above), so it keeps no CPU mask.
            command += [
                "-C",
                hex(sum(1 << cpu for cpu in threads.decode_cpus)),
                "--cpu-strict",
                "1",
            ]
        if template is not None:
            command += ["--chat-template-file", template]
        if profile == "dsv":
            command += ["--chat-template-kwargs", DSV_TEMPLATE_KWARGS]
        sampling = SAMPLING.get(profile or "", ())
        named = {x.split("=", 1)[0] for x in s.inputs.extra}
        for option, number in zip(sampling[::2], sampling[1::2]):
            if option not in named:
                command += [option, number]
        if spec.prompt_cache is None:
            command += ["--cache-ram", "0"]
        else:
            # One directory per model, named as its file is without the shard suffix.
            match = re.fullmatch(r"(.+)-\d{5}-of-\d{5}\.gguf", os_path.basename(model))
            name = match.group(1) if match else os_path.basename(model)
            if name.endswith(".gguf"):
                name = name[: -len(".gguf")]
            if spec.prompt_cache_mib is not None and spec.prompt_cache_mib < 1:
                raise ValueError("--prompt-cache-mib must be positive")
            command += [
                "--cache-disk",
                os_path.join(spec.prompt_cache, name),
                "--cache-disk-mib",
                str(spec.prompt_cache_mib or PROMPT_CACHE_MIB),
            ]
            if spec.prefix_cache is not None:
                command += ["--prefix-cache", os_path.join(spec.prefix_cache, name)]
        command += [
            "--host",
            spec.host,
            "--port",
            str(spec.port),
            "-np",
            "1",
        ]
        if experts:
            # The SSD executor reads the routed experts; their mapped pages stay unread.
            command += ["--defer-experts"]
        # Flash Attention stays the server's auto choice on every platform: on for each layer
        # whose device runs it, which is every layer wherever the backends implement it.
        if planned is not None:
            command += list(planned.server_args)
        return command + list(s.inputs.extra)

    def candidate_facts(candidate: DraftCandidate) -> Union[ModelFacts, str]:
        if candidate.parallel:
            found = s.value("draft_model_facts", binary, candidate.head)
            if isinstance(found, str):
                return found
            try:
                companion = model_facts_from(found)
                if companion.draft_spec_type is None:
                    fallback = paired_draft_kind(os_path.basename(candidate.head))
                    if fallback is not None:
                        companion = replace(companion, draft_spec_type=fallback)
                return combine_paired_facts(facts, companion)
            except ValueError as error:
                return str(error)
        found = s.value("draft_model_facts", binary, model, candidate.head, *spec.shards)
        return found if isinstance(found, str) else model_facts_from(found)

    probe_index = 0

    def measure(drafted: Planned) -> Union[Mapping[str, Any], str]:
        """The engine's decode probe of the launch DRAFTED, which drafts with its head: the
        measurement this machine keeps for the same server, model and launch, else a new one."""
        nonlocal probe_index
        value, threads, probed = launched(drafted)
        text = materialized_settings(value)
        suffix = "" if probe_index == 0 else f"-{probe_index}"
        settings = os_path.join(directory, f"decode-probe{suffix}.ssd")
        argv = server(
            value,
            threads,
            probed,
            settings,
            os_path.join(directory, f"decode-probe{suffix}-events.jsonl"),
        )
        inputs = cast(Mapping[str, object], drafted.receipt["inputs"])
        request = decode_steps.Request(
            cast(str, inputs["characteristics_sha256"]),
            hashlib.sha256(text.encode()).hexdigest(),
            tuple(paths),
            cast(str, drafted.draft_head),
            (*argv, decode_steps.FLAG),
        ).arguments()
        found = s.value("decode_steps", *request)
        if found is not None:
            return cast(Mapping[str, Any], found)
        probe_index += 1
        s.ask("write_exclusive", settings, text)
        s.emit(
            "inferssd launch: measuring the model's decode steps with its draft head; later "
            "launches reuse the measurement\n",
            "stderr",
        )
        return cast(Union[Mapping[str, Any], str], s.value("decode_probe", *request))

    # The scope the server runs in, checked before the strategy measures anything with the engine.
    # Without systemd, as in a container, the launch runs in the cgroup it starts in.
    contained = False
    if platform == "linux":
        guide = "; see docs/getting-started/quickstart.md#linux-requirements"
        if not s.value("cgroup_v2"):
            raise ValueError(
                "cgroup v2 is required for owned Linux execution: "
                "/sys/fs/cgroup/cgroup.controllers is missing" + guide
            )
        contained = not s.value("systemd")
        if contained:
            # That cgroup is the scope: the container bounds it, as MemoryMax and MemorySwapMax
            # bound a systemd scope, and the worker checks the same contract in it.
            limit, swap = cast(list[str], s.value("scope_memory"))
            if limit != str(memory) or swap != "0":
                raise ValueError(
                    "systemd is not the init system here, so the launch runs in the cgroup it "
                    f"starts in, which must limit memory to the budget ({memory} bytes) and allow "
                    f"no swap; its memory.max is {limit or 'unreadable'} and its memory.swap.max "
                    f"{swap or 'unreadable'}. In a Docker container, set --memory and "
                    "--memory-swap to the same size (see docs/getting-started/docker.md); "
                    "elsewhere, boot with systemd" + guide
                )
        else:
            uid = s.value("euid")
            if uid != 0:
                if not s.value("user_manager"):
                    raise ValueError(
                        "no systemd user manager is available: start a login session, "
                        "run `loginctl enable-linger`, or launch as root" + guide
                    )
                if not s.value("memory_controller", str(uid)):
                    raise ValueError(
                        "the memory controller is not delegated to your systemd user manager: "
                        "add Delegate=memory to a user@.service drop-in, or launch as root" + guide
                    )
    planned: Optional[Planned] = None
    if spec.strategy:

        def find_drafters() -> list[DraftCandidate]:
            candidates: list[DraftCandidate] = []
            if facts.architecture in DRAFT_ARCHITECTURES:
                mtp_head = "" if facts.embedded_draft_layers else draft_head(s, model, os_path)
                if mtp_head is not None:
                    candidates.append(DraftCandidate(mtp_head, parallel=False))
            if facts.architecture in PAIRED_DRAFT_ARCHITECTURES:
                for path in paired_drafts(s, model, os_path):
                    candidates.append(DraftCandidate(path, parallel=True))
            return candidates

        # Eligible drafters (MTP heads and paired companions), discovered once the strategy runs
        # and chosen by measured cost through one DraftHead path.
        drafter = (
            DraftHead(find_drafters, candidate_facts, measure)
            if facts.architecture in (DRAFT_ARCHITECTURES | PAIRED_DRAFT_ARCHITECTURES)
            else None
        )
        # The strategy fills what the user left unset; the checks below see the result.
        planned = plan(
            s,
            platform,
            memory,
            paths,
            lambda: facts,
            value,
            spec.threads,
            gpu_backends,
            placement,
            fit_layers=fit_layers,
            draft_head=drafter,
        )
    value, threads, planned = launched(planned)
    # The launch reads the VRAM tier's GPUs through their driver: nvidia-smi for CUDA, amdkfd for
    # ROCm. With the engine's backends unknown, the engine itself refuses a budget it has no tier
    # for.
    tier = set(TIER_BACKENDS) & set(gpu_backends or ())
    if value.at("vram.budget").value != 0 and tier:
        if not s.value("gpu_available"):
            raise ValueError(
                "typed GPU execution requires the GPUs' driver: "
                "nvidia-smi for CUDA, amdkfd for ROCm"
            )
    # A setting of the expert tier needs an engine built with a backend that carries it.
    for item in value.entries:
        backend = schema()["properties"][item.key].get("backend")
        if backend and item.origin != "default" and gpu_backends is not None:
            if not set(backend.split(",")) & set(gpu_backends):
                raise ValueError(
                    f"{item.key} ({item.location}) configures the expert tier of "
                    + " or ".join(backend.split(","))
                    + ", which this engine was built without"
                )
    # The sink's I/O thread keeps its own CPUs; decode runs on the first decode threads.
    if set(cast(tuple[int, ...], value.at("cpu.io_cpus").value)) & set(
        threads.cpus + threads.decode_cpus
    ):
        raise ValueError("cpu.io_cpus overlaps the strict compute CPUs")
    participants = cast(int, value.at("cpu.decode_participants").value)
    if threads.decode is not None and participants > threads.decode:
        raise ValueError("cpu.decode_participants exceeds the decode thread count")
    settings = os_path.join(directory, "settings.ssd")
    telemetry = os_path.join(directory, "native-events.jsonl")
    s.ask("write_exclusive", settings, materialized_settings(value))
    if planned is not None:
        receipt = json.dumps(planned.receipt, ensure_ascii=False, indent=2) + "\n"
        s.ask("write_exclusive", os_path.join(directory, "strategy.json"), receipt)
    context, batch, ubatch = pass_sizes(planned)
    if planned is not None and planned.one_pass:
        given_sizes = [name for name, size in (("-b", spec.batch), ("-ub", spec.ubatch)) if size]
        cast(list[str], planned.receipt["kept"]).extend("server " + name for name in given_sizes)
    command = server(value, threads, planned, settings, telemetry)
    if platform == "linux" and not contained:
        s.scope = (
            ["systemd-run"]
            + (["--user"] if uid != 0 else [])
            + [
                "--scope",
                "--quiet",
                "--unit=inferssd-pending.scope",
                "-p",
                "MemoryMax=" + str(memory),
                "-p",
                "MemorySwapMax=0",
            ]
        )
    # Elsewhere Flash Attention keeps the server's auto choice, on for each layer
    # whose device runs it (every CPU layer), and the settings' host.budget_mib,
    # passed as given, bounds the process in place of a scope.
    s.argv = command
    output: dict[str, object] = {
        "settings": settings,
        "telemetry": telemetry,
        "effective": value.document(),
        "profile": profile,
        "launch": {
            "decode_threads": threads.decode,
            "batch_threads": threads.batch,
            "cpus": list(threads.cpus),
            "decode_cpus": list(threads.decode_cpus),
            "context": context,
            "batch": batch,
            "ubatch": ubatch,
        },
    }
    if planned is not None:
        output["strategy"] = planned.receipt
    s.emit(json.dumps(output, ensure_ascii=False) + "\n")


def resolve_typed(
    inputs: LaunchInput,
    facts: Mapping[Fact, Reply],
    *,
    spec: LaunchSpec,
    platform: str,
    directory: str,
    memory: int,
    configured: Optional[Snapshot] = None,
) -> Resolution:
    state = State(inputs, facts)
    try:
        _resolve(state, spec, platform, directory, memory, configured)
    except AwaitFact as missing:
        return state.finish(None, missing.fact)
    return state.finish(0)
