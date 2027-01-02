"""Tests for input-embedding gradient accuracy and memory-saving execution controls."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict, cast, override

from accelerate import dispatch_model
import numpy as np
import pytest
import torch
from transformers import (
    BloomConfig,
    BloomForCausalLM,
    FalconConfig,
    FalconForCausalLM,
    MptConfig,
    MptForCausalLM,
    PreTrainedModel,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.empirical import (
    attribution as empirical_attribution,
    blankout as empirical_blankout,
    intervention as empirical_intervention,
    main as empirical_main,
)
from src.models.architecture import decoder_blocks
from src.models.wrap import wrap_attention_layers
from src.util.configs import (
    AttributionMeasurementConfig,
    BlankoutMeasurementConfig,
    EvalConfig,
    ForwardMeasurementConfig,
    HFModelConfig,
    InterventionMeasurementConfig,
)
from src.util.execution import (
    GradientMemoryScope,
    peak_gpu_memory_bytes,
    reset_peak_gpu_memory,
)

ALL_ARCH_NAMES = ["bloom", "falcon", "mpt", "qwen2", "qwen3", "smollm3"]
ROPE_ARCH_NAMES = ["qwen2", "qwen3", "smollm3"]


class _ExpectedAttribution(TypedDict):
    prob: float
    attr: list[float]
    pad_prob: float
    pad_attr: list[float]


class _ExpectedBetaGradients(TypedDict):
    target_id: int
    betas: dict[str, list[float]]


EXPECTED_ATTRIBUTION_BY_ARCH: dict[str, _ExpectedAttribution] = {
    "bloom": {
        "prob": 0.04088689014315605,
        "attr": [
            3.2649018976371735e-05,
            3.778809332288802e-05,
            6.300369568634778e-05,
            6.506108184112236e-05,
            3.804229709203355e-05,
            0.029746918007731438,
        ],
        "pad_prob": 0.03865940123796463,
        "pad_attr": [
            0.0,
            0.0,
            4.8794059694046155e-05,
            5.992622027406469e-05,
            7.859491597628221e-05,
            0.04079088196158409,
        ],
    },
    "falcon": {
        "prob": 0.04003247991204262,
        "attr": [
            0.006085572764277458,
            0.006668910384178162,
            0.006533399224281311,
            0.007424617651849985,
            0.007772510871291161,
            0.08341788500547409,
        ],
        "pad_prob": 0.03831629082560539,
        "pad_attr": [
            0.0,
            0.0,
            0.019331399351358414,
            0.01728159934282303,
            0.01593761518597603,
            0.1693791002035141,
        ],
    },
    "mpt": {
        "prob": 0.040569525212049484,
        "attr": [
            0.005992345046252012,
            0.0062149749137461185,
            0.006137124262750149,
            0.008519748225808144,
            0.007567057851701975,
            0.07480823248624802,
        ],
        "pad_prob": 0.03729376569390297,
        "pad_attr": [
            0.0,
            0.0,
            0.023816781118512154,
            0.024041108787059784,
            0.02328752912580967,
            0.16084982454776764,
        ],
    },
    "qwen2": {
        "prob": 0.03843157738447189,
        "attr": [
            0.0069189961068332195,
            0.011005743406713009,
            0.010360288433730602,
            0.007188921328634024,
            0.009665915742516518,
            0.11667023599147797,
        ],
        "pad_prob": 0.0380883514881134,
        "pad_attr": [
            0.0,
            0.0,
            0.0071091861464083195,
            0.010713420808315277,
            0.0091817956417799,
            0.09325216710567474,
        ],
    },
    "qwen3": {
        "prob": 0.03559601306915283,
        "attr": [
            0.02538335882127285,
            0.029307637363672256,
            0.00751368748024106,
            0.013080457225441933,
            0.01267036609351635,
            0.11967247724533081,
        ],
        "pad_prob": 0.03615845739841461,
        "pad_attr": [
            0.0,
            0.0,
            0.0114218071103096,
            0.03944858908653259,
            0.011961779557168484,
            0.11561641842126846,
        ],
    },
    "smollm3": {
        "prob": 0.04661823809146881,
        "attr": [
            0.001916342182084918,
            0.004249140620231628,
            0.002939636819064617,
            0.0019512914586812258,
            0.001815063296817243,
            0.02970585599541664,
        ],
        "pad_prob": 0.044748399406671524,
        "pad_attr": [
            0.0,
            0.0,
            0.003616086672991514,
            0.008597254753112793,
            0.006160310935229063,
            0.0359622985124588,
        ],
    },
}

EXPECTED_GRADIENT_BY_ARCH: dict[str, list[float]] = {
    arch: EXPECTED_ATTRIBUTION_BY_ARCH[arch]["attr"] for arch in ALL_ARCH_NAMES
}

EXPECTED_BETA_GRADIENTS_BY_ARCH: dict[str, _ExpectedBetaGradients] = {
    "bloom": {
        "target_id": 6,
        "betas": {
            "0.8": [
                2.6121408154722303e-05,
                3.0207760573830456e-05,
                5.033006164012477e-05,
                5.19866771355737e-05,
                3.0385335776372813e-05,
                0.029735976830124855,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["bloom"]["attr"],
            "1.2": [
                3.917478898074478e-05,
                4.5379136281553656e-05,
                7.571298920083791e-05,
                7.816592551534995e-05,
                4.572310717776418e-05,
                0.029757896438241005,
            ],
        },
    },
    "falcon": {
        "target_id": 6,
        "betas": {
            "0.8": [
                0.0046204086393117905,
                0.005069667939096689,
                0.0049604447558522224,
                0.0056244805455207825,
                0.005956399254500866,
                0.08014778047800064,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["falcon"]["attr"],
            "1.2": [
                0.007665987592190504,
                0.008375933393836021,
                0.008202395401895046,
                0.009347227402031422,
                0.009656080044806004,
                0.08642634004354477,
            ],
        },
    },
    "mpt": {
        "target_id": 6,
        "betas": {
            "0.8": [
                0.004553015809506178,
                0.004710812587291002,
                0.004652711562812328,
                0.006400256417691708,
                0.005714531056582928,
                0.07210172712802887,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["mpt"]["attr"],
            "1.2": [
                0.007592720445245504,
                0.00784535426646471,
                0.0077259233221411705,
                0.010807291604578495,
                0.009567858651280403,
                0.07756615430116653,
            ],
        },
    },
    "qwen2": {
        "target_id": 8,
        "betas": {
            "0.8": [
                0.005450070835649967,
                0.008777950890362263,
                0.008220127783715725,
                0.0057465010322630405,
                0.007722965907305479,
                0.11566003412008286,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["qwen2"]["attr"],
            "1.2": [
                0.00844977330416441,
                0.013258843682706356,
                0.012530784122645855,
                0.0086313271895051,
                0.011609560810029507,
                0.11763111501932144,
            ],
        },
    },
    "qwen3": {
        "target_id": 20,
        "betas": {
            "0.8": [
                0.020423395559191704,
                0.023163944482803345,
                0.006043090019375086,
                0.010505699552595615,
                0.010121239349246025,
                0.11930409073829651,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["qwen3"]["attr"],
            "1.2": [
                0.03026973269879818,
                0.03552708774805069,
                0.008948796428740025,
                0.015605385415256023,
                0.015214231796562672,
                0.11999298632144928,
            ],
        },
    },
    "smollm3": {
        "target_id": 6,
        "betas": {
            "0.8": [
                0.001257096417248249,
                0.0027027579490095377,
                0.0018436260288581252,
                0.0012364427093416452,
                0.0011711771367117763,
                0.026408540084958076,
            ],
            "1.0": EXPECTED_ATTRIBUTION_BY_ARCH["smollm3"]["attr"],
            "1.2": [
                0.0029868315905332565,
                0.006634699180722237,
                0.004600772634148598,
                0.0030044354498386383,
                0.002790606115013361,
                0.03387525677680969,
            ],
        },
    },
}


def _build_tiny_model(arch_name: str) -> PreTrainedModel:
    torch.manual_seed(29)
    model: PreTrainedModel
    match arch_name:
        case "bloom":
            model = BloomForCausalLM(
                BloomConfig(
                    vocab_size=32,
                    hidden_size=16,
                    n_layer=2,
                    n_head=2,
                    pretraining_tp=1,
                    slow_but_exact=False,
                ),
            )
        case "falcon":
            model = FalconForCausalLM(
                FalconConfig(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    alibi=True,
                    new_decoder_architecture=False,
                    parallel_attn=False,
                    multi_query=False,
                    attn_implementation="eager",
                ),
            )
        case "mpt":
            model = MptForCausalLM(
                MptConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=2,
                    n_layers=2,
                    expansion_ratio=2,
                    max_seq_len=16,
                ),
            )
        case "qwen2":
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    attn_implementation="eager",
                ),
            )
        case "qwen3":
            model = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    attn_implementation="eager",
                ),
            )
        case "smollm3":
            model = SmolLM3ForCausalLM(
                SmolLM3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    no_rope_layers=[0, 1],
                    pad_token_id=0,
                    attn_implementation="eager",
                ),
            )
        case _:
            raise ValueError(f"Unknown test architecture: {arch_name}.")
    model = model.eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    return model


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_attribution_gradients_across_architectures(arch_name: str) -> None:
    """Verify full-sequence and left-padded attribution profiles across all six architectures."""
    model = _build_tiny_model(arch_name)
    full_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full_mask = torch.ones(1, 6, dtype=torch.long)
    padded_ids = torch.tensor([[0, 0, 1, 2, 3, 4]])
    padded_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    expected = EXPECTED_ATTRIBUTION_BY_ARCH[arch_name]
    full_attr, full_prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=full_ids,
        attention_mask=full_mask,
    )
    pad_attr, pad_prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=padded_ids,
        attention_mask=padded_mask,
    )
    assert float(full_prob.item()) == pytest.approx(expected["prob"], abs=1e-6)
    assert np.allclose(full_attr[0].numpy(), expected["attr"], atol=1e-6, rtol=0.0)
    assert float(pad_prob.item()) == pytest.approx(expected["pad_prob"], abs=1e-6)
    assert np.allclose(pad_attr[0].numpy(), expected["pad_attr"], atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_wrapped_rope_attribution_gradients(arch_name: str) -> None:
    """Verify wrapped RoPE models preserve attribution profiles with checkpointing and CPU offloading."""
    model = _build_tiny_model(arch_name)
    wrap_attention_layers(model)
    full_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full_mask = torch.ones(1, 6, dtype=torch.long)
    expected = EXPECTED_ATTRIBUTION_BY_ARCH[arch_name]

    full_attr, full_prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=full_ids,
        attention_mask=full_mask,
    )
    assert float(full_prob.item()) == pytest.approx(expected["prob"], abs=1e-6)
    assert np.allclose(full_attr[0].numpy(), expected["attr"], atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_blankout_probability_gradients_across_architectures(arch_name: str) -> None:
    """Verify matched-target probability gradients across all six architectures."""
    model = _build_tiny_model(arch_name)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    target_id = EXPECTED_BETA_GRADIENTS_BY_ARCH[arch_name]["target_id"]

    gradient = empirical_blankout.probability_gradient(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        target=target_id,
    )
    assert np.allclose(
        gradient.numpy(), EXPECTED_GRADIENT_BY_ARCH[arch_name], atol=1e-6, rtol=0.0
    )


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_intervention_beta_gradients_across_architectures(arch_name: str) -> None:
    """Verify beta-scaled gradient profiles across all six architectures."""
    model = _build_tiny_model(arch_name)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    expected = EXPECTED_BETA_GRADIENTS_BY_ARCH[arch_name]

    for beta_str, expected_score in expected["betas"].items():
        score, _ = empirical_intervention.process_beta_prompt(
            model,
            beta=float(beta_str),
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_id=expected["target_id"],
        )
        assert np.allclose(score.numpy(), expected_score, atol=1e-6, rtol=0.0)


def _count_saved_tensors(model: PreTrainedModel, *, use_scope: bool) -> int:
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    embed = model.get_input_embeddings()
    assert isinstance(embed, torch.nn.Embedding)
    embeddings = embed(input_ids).detach()
    embeddings.requires_grad = True
    saved_count = 0

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal saved_count
        saved_count += 1
        return tensor

    def unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    if use_scope:
        with GradientMemoryScope(model=model):
            logits = (
                model(
                    inputs_embeds=embeddings,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                .logits[:, -1, :]
                .float()
            )
            probs = torch.softmax(logits, dim=-1)
            torch.autograd.grad(probs.max(dim=-1).values.sum(), embeddings)
        return saved_count

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        logits = (
            model(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            )
            .logits[:, -1, :]
            .float()
        )
        probs = torch.softmax(logits, dim=-1)
        torch.autograd.grad(probs.max(dim=-1).values.sum(), embeddings)
    return saved_count


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_gradient_checkpointing_reduces_saved_tensors_and_restores_blocks(
    arch_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-reentrant checkpointing lowers saved autograd tensors and restores model state."""
    model = _build_tiny_model(arch_name)
    baseline_saved = _count_saved_tensors(model, use_scope=False)
    scoped_saved = 0
    real_save_on_cpu = torch.autograd.graph.save_on_cpu

    class _CountingSaveOnCPU(real_save_on_cpu):
        def __init__(self, pin_memory: bool = False, device_type: str = "cuda") -> None:
            super().__init__(pin_memory=pin_memory, device_type=device_type)
            real_pack = self.pack_hook

            def counting_pack(
                tensor: torch.Tensor,
            ) -> tuple[torch.device, torch.Tensor]:
                nonlocal scoped_saved
                scoped_saved += 1
                return real_pack(tensor)

            self.pack_hook = counting_pack

    monkeypatch.setattr("src.util.execution.save_on_cpu", _CountingSaveOnCPU)
    _count_saved_tensors(model, use_scope=True)
    assert 0 < scoped_saved < baseline_saved
    for block in decoder_blocks(model):
        assert "forward" not in block.__dict__
    assert not bool(getattr(model, "is_gradient_checkpointing", False))


def test_gradient_memory_scope_packs_to_cpu_and_restores_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU offloading wraps autograd saved tensors and restores state after exceptions."""
    model = _build_tiny_model("qwen2")
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    embed = model.get_input_embeddings()
    assert isinstance(embed, torch.nn.Embedding)
    embeddings = embed(input_ids).detach()
    embeddings.requires_grad = True
    events: list[str] = []
    packed_devices: list[str] = []

    real_save_on_cpu = torch.autograd.graph.save_on_cpu

    class _RecordingSaveOnCPU(real_save_on_cpu):
        def __init__(self, pin_memory: bool = False, device_type: str = "cuda") -> None:
            events.append(f"init:pin={pin_memory}")
            super().__init__(pin_memory=False, device_type=device_type)
            real_pack = self.pack_hook

            def recording_pack(
                tensor: torch.Tensor,
            ) -> tuple[torch.device, torch.Tensor]:
                packed = real_pack(tensor)
                packed_devices.append(packed[1].device.type)
                return packed

            self.pack_hook = recording_pack

        @override
        def __enter__(self) -> None:
            events.append("enter")
            super().__enter__()

        @override
        def __exit__(self, *args: object) -> None:
            events.append("exit")
            super().__exit__(*args)

    monkeypatch.setattr("src.util.execution.save_on_cpu", _RecordingSaveOnCPU)
    scope = GradientMemoryScope(model=model)
    with scope:
        logits = (
            model(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            )
            .logits[:, -1, :]
            .float()
        )
        torch.autograd.grad(logits.max(dim=-1).values.sum(), embeddings)
    assert events == ["init:pin=False", "enter", "exit"]
    assert packed_devices
    assert all(device == "cpu" for device in packed_devices)

    events.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with scope:
        logits = (
            model(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            )
            .logits[:, -1, :]
            .float()
        )
        torch.autograd.grad(logits.max(dim=-1).values.sum(), embeddings)
    assert events == ["init:pin=True", "enter", "exit"]

    events.clear()

    def _enter_and_fail() -> None:
        with scope:
            assert all("forward" in block.__dict__ for block in decoder_blocks(model))
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _enter_and_fail()
    scope.close()
    assert events == ["init:pin=True", "enter", "exit"]
    assert all("forward" not in block.__dict__ for block in decoder_blocks(model))
    assert not bool(getattr(model, "is_gradient_checkpointing", False))


def test_gradient_memory_scope_preserves_accelerate_disk_offload(
    tmp_path: Path,
) -> None:
    """Verify GradientMemoryScope preserves and restores accelerate AlignDevicesHook offload state."""
    model = _build_tiny_model("qwen2")
    device_map: dict[str, str | int | torch.device] = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "lm_head": "cpu",
    }
    dispatched = dispatch_model(
        model, device_map=device_map, offload_dir=tmp_path / "offload"
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    expected = EXPECTED_ATTRIBUTION_BY_ARCH["qwen2"]

    attr, prob = empirical_attribution.output_probability_attribution(
        dispatched,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    assert float(prob.item()) == pytest.approx(expected["prob"], abs=1e-6)
    assert np.allclose(attr[0].numpy(), expected["attr"], atol=1e-6, rtol=0.0)
    assert all("forward" in block.__dict__ for block in decoder_blocks(dispatched))
    assert dispatched.model.layers[1].self_attn.q_proj.weight.device.type == "meta"


def test_gradient_memory_scope_handles_custom_module() -> None:
    """Verify GradientMemoryScope handles custom non-HF modules cleanly."""

    class _ToyCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(7)
            self.embed = torch.nn.Embedding(16, 4)
            self.out = torch.nn.Linear(4, 16)

        @override
        def forward(self, inputs_embeds: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=self.out(inputs_embeds.cumsum(1)))

    toy = _ToyCausalLM()
    x = toy.embed(torch.tensor([[1, 2, 3]])).detach()
    x.requires_grad = True
    with GradientMemoryScope(model=toy):
        y = toy(x).logits[:, -1, :].sum()
        grad = torch.autograd.grad(y, x)[0]
    assert grad.shape == x.shape
    assert torch.isfinite(grad).all()


def test_single_load_run_empirical_restores_model_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-load empirical execution preserves gradient outputs and restores model flags."""
    model = _build_tiny_model("bloom")
    samples = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
    ]
    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: list(samples),
    )
    cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "bloom_mem",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
        attribution_config=AttributionMeasurementConfig(),
        blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=3),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=2, betas=(0.8, 1.0, 1.2)
        ),
    )
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=0, no_resume=True
    )

    expected = EXPECTED_BETA_GRADIENTS_BY_ARCH["bloom"]
    with np.load(cfg.save_path / "blankout" / "blankout_profiles.npz") as blankout_npz:
        assert np.allclose(
            blankout_npz["probability_gradient_raw"][0],
            EXPECTED_GRADIENT_BY_ARCH["bloom"],
            atol=1e-6,
            rtol=0.0,
        )
    with np.load(
        cfg.save_path / "intervention" / "beta_1.2" / "beta_outputs.npz"
    ) as beta_npz:
        assert np.allclose(
            beta_npz["raw_gradient_profiles"][0],
            expected["betas"]["1.2"],
            atol=1e-6,
            rtol=0.0,
        )
    assert cast("Any", model.is_gradient_checkpointing) is False


def test_peak_gpu_memory_helpers_span_all_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify peak GPU memory helpers reset and aggregate counters across all visible CUDA devices."""
    reset_devices: list[object] = []
    peak_by_device = {0: 100, 1: 250, 2: 400}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        reset_devices.append,
    )
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_allocated",
        lambda device: peak_by_device[int(device)],
    )

    reset_peak_gpu_memory()
    assert reset_devices == []
    assert peak_gpu_memory_bytes() == 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    reset_peak_gpu_memory()
    assert reset_devices == [0, 1, 2]
    assert peak_gpu_memory_bytes() == 750
