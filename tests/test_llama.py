"""Llama-format checkpoints (ShardForge exports): no q/k/v bias, padded vocabulary.

A tiny random ``LlamaForCausalLM`` saved by transformers must load, give HF's logits, and generate
HF's greedy tokens through the paged engine; ids past ``shardforge.real_vocab_size`` are never sampled.
"""

from __future__ import annotations

import json

import pytest
import torch

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_llama_dir(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM

    path = tmp_path_factory.mktemp("tiny-llama")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=True,
                      attention_bias=False, mlp_bias=False, initializer_range=0.2,
                      bos_token_id=100, eos_token_id=100)
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.input_layernorm.weight.uniform_(0.5, 1.5)
            layer.post_attention_layernorm.weight.uniform_(0.5, 1.5)
    model.save_pretrained(path, safe_serialization=True)
    raw = json.loads((path / "config.json").read_text())
    raw["shardforge"] = {"real_vocab_size": 101}          # ids 101..127 are padding, as in ShardForge
    (path / "config.json").write_text(json.dumps(raw))
    return path


def test_llama_config_has_no_bias_and_a_real_vocab(tiny_llama_dir):
    from infer.config import ModelConfig

    cfg = ModelConfig.from_pretrained_dir(tiny_llama_dir)
    assert cfg.model_type == "llama" and cfg.attention_bias is False and cfg.real_vocab_size == 101


def test_llama_logits_match_hf(tiny_llama_dir):
    from transformers import AutoModelForCausalLM

    from infer.model.loader import load_model
    from infer.model.qwen2 import SingleSequenceCache

    ours = load_model(tiny_llama_dir, torch.float32, torch.device("cpu"))
    hf = AutoModelForCausalLM.from_pretrained(tiny_llama_dir, dtype=torch.float32,
                                              attn_implementation="eager").eval()
    ids = torch.tensor([3, 17, 42, 99, 5, 64, 7, 11])
    with torch.inference_mode():
        cache = SingleSequenceCache(ours.cfg, len(ids), torch.float32, torch.device("cpu"))
        logits = ours.compute_logits(ours(ids, torch.arange(len(ids)), cache))
        ref = hf(ids[None]).logits[0]
    torch.testing.assert_close(logits[:, :101], ref[:, :101], rtol=1e-4, atol=1e-4)
    assert torch.isinf(logits[:, 101:]).all() and (logits[:, 101:] < 0).all()


def test_llama_engine_greedy_matches_hf_and_never_samples_padding(tiny_llama_dir):
    from transformers import AutoModelForCausalLM

    from infer.config import EngineConfig
    from infer.engine.engine import LLMEngine
    from infer.engine.sequence import SamplingParams
    from infer.model.loader import load_model

    model = load_model(tiny_llama_dir, torch.float32, torch.device("cpu"), max_positions=256)
    eng = LLMEngine(EngineConfig(model=str(tiny_llama_dir), device="cpu", dtype="float32", max_model_len=256,
                                 kv_cache_mb=4), model=model, tokenizer=None)
    hf = AutoModelForCausalLM.from_pretrained(tiny_llama_dir, dtype=torch.float32,
                                              attn_implementation="eager").eval()
    prompts = [[3, 17, 42], [99, 5, 64, 7, 11, 2], [8]]
    outs = eng.generate(prompts, SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True))
    for p, out in zip(prompts, outs):
        ids, ref = torch.tensor([p]), []
        with torch.inference_mode():
            for _ in range(24):
                logits = hf(ids).logits[0, -1, :101]          # HF knows nothing of the padding rows
                tok = int(logits.argmax())
                ref.append(tok)
                ids = torch.cat([ids, torch.tensor([[tok]])], dim=1)
        assert out == ref
    sampled = eng.generate(prompts, SamplingParams(max_tokens=48, temperature=1.5, seed=1, ignore_eos=True))
    assert all(t < 101 for out in sampled for t in out)
