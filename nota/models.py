"""The two models and the beat tracker.

- Transkun (MIT, weights inside the pip package) writes down what a piano
  plays: for recordings that already are piano.
- Pop2Piano (via Hugging Face transformers) makes a piano cover of a pop
  song. Its weights are downloaded once into the Hugging Face cache
  (HF_HOME, set by the server to DATA_DIR/cache/hf).
- Essentia's RhythmExtractor2013 finds the beats; Pop2Piano uses the same
  tracker, so a cover lines up with the beats the sheet is written on.

Run `python -m nota.models download` to fetch the Pop2Piano weights ahead
of the first cover (the installer does this).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from .notation import Note

POP2PIANO = "sweetcocoa/pop2piano"
STYLES = 21  # Pop2Piano was trained on 21 arrangers: "composer1" .. "composer21"
COVER_BATCH = 8  # two-bar segments generated at once (memory vs. progress steps)


def detect_beats(wav: Path) -> list[float]:
    import essentia.standard as es

    audio = es.MonoLoader(filename=str(wav), sampleRate=44100)()
    _, ticks, *_ = es.RhythmExtractor2013(method="multifeature")(audio)
    return [float(t) for t in ticks]


def transcribe(wav: Path, midi_out: Path) -> list[Note]:
    """Piano recording -> notes. Writes the raw result to `midi_out`."""
    import importlib.resources

    import moduleconf
    import soundfile
    import torch
    from transkun.Data import writeMidi

    base = importlib.resources.files("transkun") / "pretrained"
    conf = moduleconf.parseFromFile(str(base / "2.0.conf"))
    model = conf["Model"].module.TransKun(conf=conf["Model"].config)
    checkpoint = torch.load(str(base / "2.0.pt"), map_location="cpu")
    model.load_state_dict(checkpoint.get("best_state_dict") or checkpoint["state_dict"], strict=False)
    model.eval()

    audio, fs = soundfile.read(str(wav), dtype="float32", always_2d=True)
    if fs != model.fs:
        import soxr

        audio = soxr.resample(audio, fs, model.fs)
    with torch.inference_mode():
        found = model.transcribe(torch.from_numpy(audio))
    midi = writeMidi(found)
    midi.write(str(midi_out))
    return _notes(midi)


def _pop2piano():
    """(model class, processor loader), with two fixes for current libraries:

    - `Pop2PianoProcessor.from_pretrained` is broken in transformers 5, so the
      processor is built from its feature extractor and tokenizer.
    - The tokenizer can decode a note that ends where it starts; pretty_midi
      0.2.11+ refuses those, so they are dropped (they were silent anyway).
    """
    import numpy as np
    from transformers import Pop2PianoFeatureExtractor, Pop2PianoForConditionalGeneration, Pop2PianoProcessor, Pop2PianoTokenizer

    class Processor:
        @staticmethod
        def from_pretrained(name):
            tokenizer = Pop2PianoTokenizer.from_pretrained(name)
            notes_to_midi = tokenizer.notes_to_midi

            def audible_notes_to_midi(notes, beatstep, offset_sec=0.0):
                notes = np.asarray(notes).reshape(-1, 4)
                if len(notes):
                    notes = notes[beatstep[notes[:, 1]] > beatstep[notes[:, 0]]]
                return notes_to_midi(notes, beatstep, offset_sec=offset_sec)

            tokenizer.notes_to_midi = audible_notes_to_midi
            return Pop2PianoProcessor(feature_extractor=Pop2PianoFeatureExtractor.from_pretrained(name), tokenizer=tokenizer)

    return Pop2PianoForConditionalGeneration, Processor


def cover(wav: Path, midi_out: Path, style: int = 1, progress: Callable[[float], None] = lambda f: None) -> list[Note]:
    """Pop song -> piano cover notes. Writes the raw result to `midi_out`."""
    import librosa
    import torch
    import torch.nn.functional as F

    Pop2PianoForConditionalGeneration, Pop2PianoProcessor = _pop2piano()
    style = min(max(int(style), 1), STYLES)
    model = Pop2PianoForConditionalGeneration.from_pretrained(POP2PIANO)
    model.eval()
    processor = Pop2PianoProcessor.from_pretrained(POP2PIANO)

    audio, sr = librosa.load(str(wav), sr=44100)
    inputs = processor(audio=audio, sampling_rate=sr, return_tensors="pt")
    features = inputs["input_features"]
    total = features.shape[0]
    parts = []
    with torch.inference_mode():
        for i in range(0, total, COVER_BATCH):
            parts.append(model.generate(input_features=features[i : i + COVER_BATCH], composer=f"composer{style}"))
            progress(min(1.0, (i + COVER_BATCH) / total))
    pad = model.generation_config.pad_token_id or 0
    width = max(p.shape[1] for p in parts)
    tokens = torch.cat([F.pad(p, (0, width - p.shape[1]), value=pad) for p in parts])
    midi = processor.batch_decode(token_ids=tokens, feature_extractor_output=inputs)["pretty_midi_objects"][0]
    midi.write(str(midi_out))
    return _notes(midi)


def _notes(midi) -> list[Note]:
    return [
        Note(n.pitch, float(n.start), float(n.end), n.velocity)
        for inst in midi.instruments
        if not inst.is_drum
        for n in inst.notes
    ]


def download() -> None:
    """Fetch the models that are not in pip packages, so the first job does not wait."""
    from . import config, separate

    Pop2PianoForConditionalGeneration, Pop2PianoProcessor = _pop2piano()
    Pop2PianoForConditionalGeneration.from_pretrained(POP2PIANO)
    Pop2PianoProcessor.from_pretrained(POP2PIANO)
    print("Pop2Piano ready")
    separate.download(config.load().cache_dir)
    print("vocal model ready")


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        print("usage: python -m nota.models download")
