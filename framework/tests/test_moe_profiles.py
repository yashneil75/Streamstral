"""Keep the launcher's profile selection in sync with native SSD text decoders."""

import json
import re
from dataclasses import replace
from pathlib import Path
from statistics import quantiles

import pytest
from test_strategy_derive import X86, drive, machine
from test_strategy_inputs import Q8_0, dense, engine_facts, moe
from test_typed_launch import model_file, qwen_like, resolve, setup

from inferssd.contracts import ContractError
from inferssd.engine.model import validate
from inferssd.launch.typed import PROFILES, SSD_ARCHITECTURES
from inferssd.machine.command import launch_refusal
from inferssd.strategy.derive import drive_rate
from inferssd.strategy.estimate import drive_iqr
from inferssd.strategy.inputs import facts_from_engine, model_facts_from, model_facts_json
from inferssd.strategy.kernels import gpu_expert_refusal


def native_decoders():
    src = Path(__file__).resolve().parents[2] / "engine/src"
    arch = (src / "llama-arch.cpp").read_text(encoding="utf-8")
    names = dict(re.findall(r'\{\s*(LLM_ARCH_\w+),\s*"([^"]+)"', arch))
    adapter = (src / "ssd/model-adapter.cpp").read_text(encoding="utf-8")

    def cases(source, function):
        body = source.split(function, 1)[1].split("default:", 1)[0]
        return set(re.findall(r"case (LLM_ARCH_\w+):", body))

    routed = cases(adapter, "expert_requirements describe_experts(")
    diffusion = cases(arch, "bool llm_arch_is_diffusion(")
    return {names[key] for key in routed - diffusion}


def test_profiles_cover_native_ssd_decoders():
    assert set(SSD_ARCHITECTURES) == native_decoders()
    assert set(PROFILES) == set(SSD_ARCHITECTURES.values())
    assert list(PROFILES)[:7] == [
        "dsv",
        "muse",
        "kimi-k3",
        "qwen4exp",
        "qwen35moe",
        "gemma4",
        "minimax-m3",
    ]


def ungated_facts(arch, path):
    # Match the absent gate in engine/tests/ssd/test-model-facts.cpp.
    tensors, kv = moe(
        "toy", layers=2, experts=8, used=2, latent=3072, hidden=768, gate=Q8_0, up=Q8_0, down=Q8_0
    )
    raw = engine_facts(tensors, kv, path=path)
    raw["architecture"] = arch
    raw["metadata"] = {"general.architecture": arch, f"{arch}.expert_used_count": 2}
    raw["tensors"] = [t for t in raw["tensors"] if ".ffn_gate_exps." not in t["name"]]
    layout = raw["experts"]
    (fmt,) = layout["formats"]
    layout["expert_bytes"] -= fmt["gate"]["bytes"]
    layout["expert_read_bytes"] -= layout["read_bytes"]["gate"]
    fmt["gate"] = {"type": "none", "bytes": 0}
    layout["read_bytes"]["gate"] = 0
    return raw


def test_ungated_drive_measurements_use_two_reads_per_expert():
    # Each Q8_0 projection is 2.39 MiB, nearer 4 MiB than 1 MiB on the log scale.
    # Counting a third request would put the mean below the 2 MiB boundary.
    raw = validate(ungated_facts("nemotron_h_moe", "model.gguf"))
    experts = facts_from_engine(raw).experts
    c = machine(X86)
    rate, why = drive_rate(c, experts, drive(c))
    assert "4 MiB reads at QD 16" in why
    # The estimate must sample the same point as the launch.
    point = next(
        row for row in c["storage"][0]["random_read"] if row["bytes"] == 4 << 20 and row["qd"] == 16
    )
    assert rate == pytest.approx(point["Bps"] / 1e9)
    samples = point["Bps_runs"]
    low, _, high = quantiles(samples, method="inclusive")
    assert drive_iqr(c, experts, drive(c), point["Bps"]) == pytest.approx((low, high, len(samples)))


@pytest.mark.parametrize("arch", sorted(native_decoders() - {"deepseek41", "muse-spark"}))
def test_routed_decoder_uses_gguf_defaults(tmp_path, arch):
    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    # Exercise the launcher after the engine has admitted the layout, not native loading.
    ungated = arch in ("ergo", "nemochonk", "nemotron_h_moe")
    raw = (
        validate(ungated_facts(arch, spec.model))
        if ungated
        else engine_facts(*qwen_like(arch), path=spec.model)
    )
    facts = facts_from_engine(raw)
    host["model_facts"] = model_facts_json(facts)
    assert model_facts_from(host["model_facts"]) == facts
    if ungated:
        assert [r.name for r in facts.experts.roles] == ["up", "down"]
        assert facts.experts.routed_bytes == sum(
            t["bytes"] for t in raw["tensors"] if "_exps.weight" in t["name"]
        )
        assert gpu_expert_refusal(facts.experts) is None
    assert launch_refusal(raw) is None
    result = resolve(replace(inputs, profile=""), spec, adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] == arch
    assert "--defer-experts" in result.argv
    assert "--chat-template-file" not in result.argv
    assert "--temp" not in result.argv


def test_dense_llama_keeps_the_ordinary_graph(tmp_path):
    inputs, spec, host, adapter, out = setup(tmp_path, automatic=True)
    model_file(Path(spec.model), host, *dense("llama"))
    result = resolve(replace(inputs, profile=""), spec, adapter, out)
    assert json.loads(result.outputs[-1].text)["profile"] is None
    assert "--defer-experts" not in result.argv


def test_missing_gate_is_only_valid_for_ungated_layouts():
    raw = ungated_facts("qwen3moe", "model.gguf")
    with pytest.raises(ContractError, match="gate"):
        validate(raw)
    raw["architecture"] = "ergo"
    raw["experts"]["formats"][0]["gate"]["type"] = "q8_0"
    with pytest.raises(ContractError, match="gate"):
        validate(raw)


def test_ungated_record_checks_architecture_and_layer_formats():
    raw = validate(ungated_facts("ergo", "model.gguf"))
    record = model_facts_json(facts_from_engine(raw))
    with pytest.raises(ContractError, match="gate"):
        model_facts_from({**record, "architecture": "qwen3moe"})
    record["experts"]["layer_formats"] = [{"up": "Q8_0", "gate": "Q8_0", "down": "Q8_0"}]
    with pytest.raises(ContractError, match="gate"):
        model_facts_from(record)
    record["experts"]["layer_formats"][0]["gate"] = "NONE"
    assert gpu_expert_refusal(model_facts_from(record).experts) is None
