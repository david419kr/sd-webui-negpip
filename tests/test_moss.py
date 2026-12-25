"""Regression checks for the pinned flyfront MOSS implementation and its adapter."""
import contextlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
FORGE = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(FORGE), str(FORGE / 'modules_forge/packages')]
_argv = sys.argv[:]
sys.argv[:] = sys.argv[:1]
try:
    import negpip_moss as adapter
    import negpip_moss_flyfront as reference
finally:
    sys.argv[:] = _argv


def test_raw_negative_strength_reaches_image_values_without_encoder_scaling():
    encoder, mask = reference._weight_masks([1, -0.5, -1, -3, 2], 1.0)
    assert encoder == [1] * 5
    assert mask[:, 0].tolist() == [1, -0.5, -1, -3, 2]
    assert mask[:, 1].tolist() == [1, -1, -1, -1, 1]
    _, stronger = reference._weight_masks([-3], 2.0)
    assert stronger.tolist() == [[-9, -1]]


def test_compatibility_mode_keeps_encoder_magnitude_and_value_sign():
    encoder, mask = reference._weight_masks([1, -3, 0.5], 0.0)
    assert encoder == [1, 3, 0.5]
    assert mask.tolist() == [[1], [-1], [1]]


@pytest.fixture(scope='module')
def backend():
    tokenizer = AutoTokenizer.from_pretrained(FORGE / 'backend/huggingface/OpenMOSS-Team/MOSS-Image-SFT/tokenizer', local_files_only=True)
    model = type('MOSSImage', (), {})()
    model.text_processing_engine_qwen = SimpleNamespace(tokenizer=SimpleNamespace(tokenizer=tokenizer), llama_template='<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n')
    return reference._NativeBackend(model, None)


def test_plain_prompt_uses_exact_native_tokens(backend):
    prompt = 'A red ceramic mug on a gray table.'
    ids, weights = reference._tokenize_line_negpip(backend, prompt, 'Original')
    assert ids == backend.token_ids(prompt)
    assert weights == [1] * len(ids)


@pytest.mark.parametrize('phrase', ['red fox', '빨간 여우', '红色狐狸'])
def test_phrase_weight_and_template_are_aligned(backend, phrase):
    prompt = f'A ({phrase}:-3) on a table.'
    ids, weights = reference._tokenize_line_negpip(backend, prompt, 'Original')
    assert len(ids) == len(weights)
    assert -3 in weights
    decoded = backend.hf_tokenizer.decode(ids)
    assert phrase in decoded and ':-3' not in decoded
    assert decoded.count('<|im_start|>user') == 1


def test_layout_weights_only_captions_and_preserves_data(backend):
    layout = {'summary': {'caption': 'A (red fox:-3)', 'meta': ['(poster:-8)']}, 'items': [{'caption': 'A title', 'text': '(MOSS:-9)', 'bbox': [-400, -300, 400, 300]}]}
    parsed = reference._parse_line(backend, json.dumps(layout), 'Original')
    clean = json.loads(''.join(text for text, _ in parsed))
    assert clean['summary']['caption'] == 'A red fox'
    assert clean['summary']['meta'] == layout['summary']['meta']
    assert clean['items'] == layout['items']
    assert {weight for _, weight in parsed} == {1, -3}


def test_joint_block_applies_magnitude_only_to_image_queries(monkeypatch):
    module = ModuleType('negpip_test_moss_backend')
    module.modulated_rms_norm = lambda x, *args: x
    module.gated_residual = lambda x, y, gate: x + y * gate
    module.linear_input_act = lambda *args: torch.zeros(1, 5, 4)
    module.weights_manual_cast = lambda *args: (torch.ones(4), None, None)
    module.main_stream_worker = lambda *args: contextlib.nullcontext()
    module.ck = SimpleNamespace(rms_rope_split_half=lambda q, k, *args: (q, k))
    received = []
    def attention(q, k, v, heads, **kwargs):
        received.append((q.shape[1], v.clone()))
        return torch.zeros_like(q)
    module.attention_function = attention
    monkeypatch.setitem(sys.modules, module.__name__, module)
    block = type('Block', (), {'__module__': module.__name__})()
    block.fused_qkv = False
    block.num_heads = 1
    block.norm1 = block.norm2 = None
    block.q_norm = SimpleNamespace(eps=1e-6)
    block.k_norm = None
    block.proj = {name: torch.nn.Identity() for name in ('q', 'k', 'v', 'o', 'ffn_up_gate', 'ffn_down')}
    values = torch.ones(1, 5, 4)
    mask = torch.tensor([[[-3.0, -1.0], [1.0, 1.0]]])
    mods = (0, 0, 1, 0, 0, 0)
    reference._NativeBackend.block_forward(None, block, (values, mods, None), {}, mask)
    assert received[0][0] == 2
    assert received[0][1][0, :, 0].tolist() == [1, 1, 1, -1, 1]
    assert received[1][0] == 3
    assert received[1][1][0, :, 0].tolist() == [1, 1, 1, -3, 1]


def test_only_joint_blocks_are_hooked_and_restored(backend, monkeypatch):
    def block_forward(*args, **kwargs):
        return 'original'
    block = SimpleNamespace(forward=block_forward)
    text_block = SimpleNamespace(forward=block_forward)
    dit = SimpleNamespace(layers=[block], text_embedder=SimpleNamespace(blocks=[text_block]))
    monkeypatch.setattr(reference, '_BACKEND', backend)
    reference._hook_block_forwards(dit, False)
    assert block.forward is not block_forward
    assert text_block.forward is block_forward
    assert block.forward(None) == 'original'
    reference._hook_block_forwards(dit, True)
    assert block.forward is block_forward
    assert text_block.forward is block_forward


def test_adapter_defaults_to_strength_one_without_global_state_leak():
    model = SimpleNamespace(forge_objects=SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=None))))
    assert adapter.MossNegPiP(model).v_scaling == 1.0
    assert adapter.MossNegPiP(model, 0).v_scaling == 0.0
    assert adapter.MossNegPiP(model, 3).v_scaling == 2.0
    assert adapter._V_SCALING.get() == 0.0
