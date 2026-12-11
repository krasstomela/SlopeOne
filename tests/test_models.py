import json
import os

import numpy as np
import pretty_midi
import pytest
import soundfile
import torch

from nota import audio, models, pipeline
from nota.notation import Note


class FakeProcessor:
    """Stands in for Pop2PianoProcessor: 20 two-bar segments."""

    decoded = None

    @classmethod
    def from_pretrained(cls, name):
        assert name == models.POP2PIANO
        return cls()

    def __call__(self, audio, sampling_rate, return_tensors):
        assert sampling_rate == 44100 and return_tensors == "pt"
        return {"input_features": torch.zeros(20, 5, 3), "beatsteps": "b", "extrapolated_beatstep": "e"}

    def batch_decode(self, token_ids, feature_extractor_output):
        FakeProcessor.decoded = token_ids
        pm = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(0)
        piano.notes.append(pretty_midi.Note(80, 60, 1.0, 1.5))
        pm.instruments.append(piano)
        return {"pretty_midi_objects": [pm]}


class FakeModel:
    composers = []

    class generation_config:
        pad_token_id = 0

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def eval(self):
        pass

    def generate(self, input_features, composer):
        FakeModel.composers.append(composer)
        n = input_features.shape[0]
        length = 3 + len(FakeModel.composers)  # every batch comes back a different length
        return torch.full((n, length), len(FakeModel.composers))


def test_cover_generates_in_batches_and_pads_them_together(tmp_path, monkeypatch):
    import librosa

    monkeypatch.setattr(models, "_pop2piano", lambda: (FakeModel, FakeProcessor))
    monkeypatch.setattr(librosa, "load", lambda path, sr: (np.zeros(sr), sr))
    FakeModel.composers = []
    steps = []
    notes = models.cover(tmp_path / "a.wav", tmp_path / "out.mid", style=7, progress=steps.append)
    assert FakeModel.composers == ["composer7"] * 3  # 20 segments in batches of 8
    assert steps == [0.4, 0.8, 1.0]
    tokens = FakeProcessor.decoded
    assert tokens.shape == (20, 6)
    assert tokens[0].tolist() == [1, 1, 1, 1, 0, 0]  # first batch padded at the end
    assert tokens[-1].tolist() == [3] * 6
    assert notes == [Note(60, 1.0, 1.5, 80)]
    assert (tmp_path / "out.mid").exists()


def test_pipeline_from_upload_to_pdf(tmp_path, monkeypatch, capsys):
    """The whole pipeline with the model replaced: decode, sheet, PDF, cleanup."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "job"
    folder.mkdir()
    soundfile.write(folder / "upload.flac", np.zeros((44100 * 3, 2), dtype="float32"), 44100)
    (folder / "job.json").write_text(json.dumps({"mode": "transcribe", "source": "file", "upload": "upload.flac", "filename": "Benim şarkım 🎵.flac", "meter": 3, "lang": "tr"}))

    beat = 0.5
    played = [Note(60 + i % 8, i * beat, (i + 1) * beat) for i in range(24)]

    def fake_transcribe(wav, midi_out):
        assert wav.name == "audio.wav" and soundfile.info(wav).samplerate == 44100
        midi_out.write_bytes(b"MThd")
        return played

    monkeypatch.setattr(models, "transcribe", fake_transcribe)
    monkeypatch.setattr(models, "detect_beats", lambda wav: [i * beat for i in range(30)])
    pipeline.run(folder)
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["stage"] for r in reports if "stage" in r] == ["decode", "transcribe", "sheet", "pdf", "audio"]
    assert reports[0]["title"] == "Benim şarkım"
    done = reports[-1]
    assert done["done"] and done["pages"] == 1 and done["bpm"] == 120 and done["bars"] == 8
    assert done["audio"] == audio.available()
    files = ["beats.json", "job.json", "performance.mid", "sheet.musicxml", "sheet.pdf"]
    assert sorted(p.name for p in folder.iterdir()) == sorted(files + ["sheet.m4a"] * audio.available())
    assert "<beats>3</beats>" in (folder / "sheet.musicxml").read_text()


def test_pipeline_finishes_the_sheet_when_the_player_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "job"
    folder.mkdir()
    soundfile.write(folder / "upload.wav", np.zeros((44100, 2), dtype="float32"), 44100)
    (folder / "job.json").write_text(json.dumps({"mode": "transcribe", "source": "file", "upload": "upload.wav", "filename": "a.wav"}))
    monkeypatch.setattr(models, "transcribe", lambda wav, midi_out: [Note(60 + i, i * 0.5, i * 0.5 + 0.5) for i in range(8)])
    monkeypatch.setattr(models, "detect_beats", lambda wav: [i * 0.5 for i in range(12)])

    def broken(sheet, out):
        raise OSError("no sound card")

    monkeypatch.setattr(audio, "render", broken)
    pipeline.run(folder)
    done = [json.loads(line) for line in capsys.readouterr().out.splitlines()][-1]
    assert done["done"] and done["audio"] is False
    assert (folder / "sheet.pdf").exists() and not (folder / "sheet.m4a").exists()


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="runs the real Transkun model (about 20 s); set RUN_SLOW=1")
def test_transkun_on_a_rendered_piano(tmp_path):
    import shutil
    import subprocess

    sf2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    if not shutil.which("fluidsynth") or not os.path.exists(sf2):
        pytest.skip("needs fluidsynth and FluidR3_GM")
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    melody = [67, 69, 71, 72, 74, 72, 71, 69]
    for i, p in enumerate(melody):
        piano.notes.append(pretty_midi.Note(90, p, 0.5 + i * 0.5, 0.95 + i * 0.5))
    pm.instruments.append(piano)
    pm.write(str(tmp_path / "in.mid"))
    subprocess.run(["fluidsynth", "-ni", "-r", "44100", "-F", str(tmp_path / "in.wav"), sf2, str(tmp_path / "in.mid")], check=True, capture_output=True)
    notes = models.transcribe(tmp_path / "in.wav", tmp_path / "out.mid")
    assert [n.pitch for n in sorted(notes, key=lambda n: n.start)] == melody


def beat_track(seconds=12, bpm=100, sr=44100):
    """Piano-like tones on every beat, with a lower note on each bar line."""
    t = np.arange(int(sr * 0.4)) / sr
    audio = np.zeros(int(seconds * sr), dtype="float32")
    for i, start in enumerate(np.arange(0.5, seconds - 0.5, 60 / bpm)):
        freq = 220.0 if i % 4 == 0 else 440.0 * 2 ** ((i % 7) / 12)
        tone = (np.sin(2 * np.pi * freq * t) * np.exp(-6 * t)).astype("float32")
        s = int(start * sr)
        audio[s : s + len(tone)] += 0.5 * tone
    return np.stack([audio, audio], axis=1)


def test_cover_pipeline_with_a_real_pop2piano(tmp_path, monkeypatch, capsys, tiny_pop2piano):
    """The real transformers loading, features, generation and decoding, on a
    tiny random model: catches breaking changes in transformers offline."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(models, "POP2PIANO", str(tiny_pop2piano))
    folder = tmp_path / "job"
    folder.mkdir()
    soundfile.write(folder / "upload.wav", beat_track(), 44100)
    (folder / "job.json").write_text(json.dumps({"mode": "cover", "source": "file", "upload": "upload.wav", "filename": "beat.wav", "style": 5}))
    pipeline.run(folder)
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["stage"] for r in reports if "stage" in r] == ["decode", "cover", "sheet", "pdf", "audio"]
    assert [r["progress"] for r in reports if r.get("progress")] [-1] == 1.0
    done = reports[-1]
    assert done.get("done"), reports
    assert done["notes"] > 0 and done["pages"] >= 1
    assert (folder / "sheet.pdf").read_bytes().startswith(b"%PDF")
    assert pretty_midi.PrettyMIDI(str(folder / "performance.mid")).instruments[0].notes


def melody_job(tmp_path, monkeypatch, voice):
    """A melody job whose separation is replaced: `voice(t)` makes the voice,
    the rest is a C major then an F major chord."""
    from nota import separate

    sr = 44100
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "job"
    folder.mkdir()
    t = np.arange(8 * sr) / sr
    soundfile.write(folder / "upload.wav", np.zeros((len(t), 2), dtype="float32"), sr)
    (folder / "job.json").write_text(json.dumps({"mode": "melody", "source": "file", "upload": "upload.wav", "filename": "Şarkı.wav", "lang": "tr"}))
    rest = np.zeros_like(t)
    for start, chord in ((0, (48, 52, 55)), (4, (53, 57, 60))):
        span = (t >= start) & (t < start + 4)
        for p in chord:
            rest[span] += 0.2 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t[span])

    def fake_split(wav, cache_dir, progress):
        progress(0.5)
        progress(1.0)
        return np.stack([voice(t)] * 2), np.stack([rest] * 2), sr

    monkeypatch.setattr(separate, "split", fake_split)
    monkeypatch.setattr(models, "detect_beats", lambda wav: [i * 0.5 for i in range(17)])
    return folder


def test_melody_pipeline(tmp_path, monkeypatch, capsys):
    def sing(t):  # quarter notes E4 G4 C5 G4 ... at 120 BPM
        tune = [64, 67, 72, 67] * 4
        y = np.zeros_like(t)
        for i, p in enumerate(tune):
            span = (t >= i * 0.5) & (t < i * 0.5 + 0.45)
            y[span] = 0.3 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t[span])
        return y

    folder = melody_job(tmp_path, monkeypatch, sing)
    pipeline.run(folder)
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["stage"] for r in reports if "stage" in r] == ["decode", "separate", "melody", "sheet", "pdf", "audio"]
    done = reports[-1]
    assert done["done"] and done["bpm"] == 120 and done["key"] == "C major", reports
    text = (folder / "sheet.musicxml").read_text()
    assert "<creator type=\"composer\">Melodi ve akorlar</creator>" in text
    assert text.count("<harmony") == 2  # C, then F
    assert pretty_midi.PrettyMIDI(str(folder / "performance.mid")).instruments[0].notes


def test_melody_pipeline_without_singing(tmp_path, monkeypatch, capsys):
    folder = melody_job(tmp_path, monkeypatch, np.zeros_like)
    pipeline.main([str(folder)])
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"error": "no_voice"}
