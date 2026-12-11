import json

import pytest


@pytest.fixture(scope="session")
def tiny_pop2piano(tmp_path_factory):
    """A tiny Pop2Piano with random weights, saved the way the real one is
    (model, generation config with the 21 composers, feature extractor and
    vocabulary), so the real loading and decoding code runs offline."""
    import torch
    from transformers import GenerationConfig, Pop2PianoConfig, Pop2PianoFeatureExtractor, Pop2PianoForConditionalGeneration, Pop2PianoTokenizer

    out = tmp_path_factory.mktemp("pop2piano")
    vocab = {}
    for kind, count in (("SPECIAL", 2), ("NOTE", 128), ("VELOCITY", 2), ("TIME", 100)):
        for i in range(count):
            vocab[f"{i}_TOKEN_{kind}"] = len(vocab)
    (out / "vocab.json").write_text(json.dumps(vocab))
    Pop2PianoTokenizer(vocab=str(out / "vocab.json")).save_pretrained(out)
    Pop2PianoFeatureExtractor().save_pretrained(out)
    torch.manual_seed(0)
    model = Pop2PianoForConditionalGeneration(Pop2PianoConfig(num_layers=1, num_decoder_layers=1, num_heads=2, d_ff=256))
    model.generation_config = GenerationConfig(
        pad_token_id=0,
        eos_token_id=1,
        forced_eos_token_id=1,  # random weights never end a sequence by themselves
        decoder_start_token_id=0,
        max_length=48,
        composer_to_feature_token={f"composer{i}": 2051 + i for i in range(1, 22)},
    )
    model.save_pretrained(out)
    return out
