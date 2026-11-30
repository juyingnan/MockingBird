"""Single-pass, unpadded frozen wav2vec 2.0 Base extraction for the replication."""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..analysis.cross_protocol import PROTOCOL_COMMIT, check_file, historical_inputs, metadata, protocol, read_json
from ..analysis.m3 import git_provenance, sha256_file
from ..data.manifest import write_json
from ..data.ravdess import parse_ravdess_file
from .extract import load_audio_16khz
from .pooling import attention_masked_mean

INPUTS = Path("artifacts/w2v2_inputs")
CACHE = Path("artifacts/embeddings/ravdess/facebook_wav2vec2-base")
HEAD_KEYS = {"quantizer.codevectors", "quantizer.weight_proj.weight", "quantizer.weight_proj.bias",
             "project_q.weight", "project_q.bias", "project_hid.weight", "project_hid.bias"}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_backbone(state, model) -> dict:
    unused = {k for k in state if not k.startswith("wav2vec2.")}
    if unused != HEAD_KEYS:
        raise ValueError("unexpected pretrained-head tensor inventory")
    backbone = {}
    for key, tensor in state.items():
        if key in unused:
            continue
        name = key.removeprefix("wav2vec2.")
        name = name.replace("pos_conv_embed.conv.weight_g", "pos_conv_embed.conv.parametrizations.weight.original0")
        name = name.replace("pos_conv_embed.conv.weight_v", "pos_conv_embed.conv.parametrizations.weight.original1")
        backbone[name] = tensor
    loaded = model.state_dict()
    if set(backbone) != set(loaded) or any(not torch.equal(loaded[k], v) for k, v in backbone.items()):
        raise ValueError("missing, changed or randomly initialized encoder backbone tensors")
    return {"backbone_tensors_verified": len(loaded), "unused_pretraining_head": sorted(unused)}


def runtime(config):
    from transformers import AutoFeatureExtractor, Wav2Vec2Model

    directory = INPUTS / "checkpoint"
    for name, expected in config["checkpoint_sha256"].items():
        check_file(directory / name, expected)
    processor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained(directory, local_files_only=True, use_safetensors=False, weights_only=True)
    model.eval().requires_grad_(False)
    if ((model.config.model_type, model.config.num_hidden_layers, model.config.hidden_size,
         model.config.feat_extract_norm) != ("wav2vec2", 12, 768, "group") or
            processor.sampling_rate != 16000 or processor.return_attention_mask or not processor.do_normalize):
        raise ValueError("unexpected model or processor configuration")
    audit = check_backbone(torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True), model)
    return processor, model, audit


@torch.inference_mode()
def pooled(waveform, processor, model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("cannot extract from an unfrozen/training backbone")
    inputs = processor(waveform, sampling_rate=16000, padding=False, return_attention_mask=False, return_tensors="pt")
    if "attention_mask" in inputs or inputs["input_values"].shape != (1, len(waveform)):
        raise ValueError("wav2vec requires a single unpadded, unmasked input")
    output = model(input_values=inputs["input_values"], output_hidden_states=True, return_dict=True)
    states = output.hidden_states
    frames = int(model._get_feat_extract_output_lengths(len(waveform)))
    if len(states) != 13 or frames <= 0 or any(s.shape != (1, frames, 768) or s.dtype != torch.float32 for s in states):
        raise ValueError("invalid hidden-state or valid-frame inventory")
    mask = torch.ones((1, frames), dtype=torch.bool)
    values = np.stack([attention_masked_mean(s, mask)[0].numpy() for s in states]).astype(np.float16)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite pooled representation")
    return values, frames


def archive_audio(config, rows):
    directory = INPUTS / "release"
    archive_path = directory / config["archive"]
    check_file(archive_path, config["audio_archive_sha256"])
    paths = []
    with zipfile.ZipFile(archive_path) as archive:
        names = {Path(n).name: n for n in archive.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n}
        if set(names) != {Path(r.path).name for r in rows}:
            raise ValueError("archive WAV inventory differs from the frozen manifest")
        for row in rows:
            name = Path(row.path).name
            path = directory / "wav" / name
            if replace(parse_ravdess_file(path), path=row.path) != row:
                raise ValueError(f"WAV header or labels differ from manifest for {row.utterance_id}")
            check_file(path, hashlib.sha256(archive.read(names[name])).hexdigest())
            paths.append(path)
    return paths


def validate_cache(config, rows):
    meta = read_json(CACHE / "metadata.json")
    identity = meta["identity"]
    if (digest(identity) != meta["fingerprint"] or identity["revision"] != config["revision"]
            or identity["model_id"] != config["model_id"] or identity["weights"] != config["checkpoint_sha256"]
            or identity["archive"] != config["audio_archive_sha256"] or identity["manifest"] != config["manifest_sha256"]
            or identity["ids"] != [r.utterance_id for r in rows] or len(identity["valid_frames"]) != len(rows)
            or min(identity["valid_frames"]) < 1 or identity["policy"] != "unpadded-single-no-forward-mask-f32-mean-f16"
            or set(identity["arrays"]) != {f"layer_{i:02d}.npy" for i in range(13)}):
        raise ValueError("cache is incomplete or bound to another extraction")
    for name, expected in identity["arrays"].items():
        path = CACHE / name
        check_file(path, expected)
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != (len(rows), 768) or values.dtype != np.float16 or not np.isfinite(values).all():
            raise ValueError("invalid cached features")
    return meta


def extract():
    config = protocol()
    rows, _, source = metadata(config)
    if CACHE.exists():
        print("Reusing verified cache:", validate_cache(config, rows)["fingerprint"])
        return
    provenance = git_provenance()
    historical_inputs(config)
    paths = archive_audio(config, rows)
    torch.set_num_threads(config["extraction_threads"])
    torch.set_num_interop_threads(1)
    processor, model, audit = runtime(config)
    start = time.monotonic()
    smoke = list(map(int, source["indices"]["A"][:config["smoke_n"]]))
    smoke_set = set(smoke)
    order = smoke + [i for i in range(len(rows)) if i not in smoke_set]
    values = np.empty((len(rows), 13, 768), dtype=np.float16)
    frames = np.zeros(len(rows), dtype=int)
    for n, index in enumerate(order, 1):
        values[index], frames[index] = pooled(load_audio_16khz(paths[index]), processor, model)
        if n == len(smoke):
            if len(set(smoke)) != config["smoke_n"] or not np.all(frames[smoke] > 0) or not np.isfinite(values[smoke]).all():
                raise ValueError("A-only extraction smoke failed")
            smoke_seconds = time.monotonic() - start
            print(f"A-only smoke passed: {n} recordings in {smoke_seconds:.1f}s", flush=True)
        elif n % 120 == 0:
            print(f"Extracted {n}/{len(rows)}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for i in range(13):
        path = CACHE / f"layer_{i:02d}.npy"
        np.save(path, values[:, i], allow_pickle=False)
        arrays[path.name] = sha256_file(path)
    identity = {"model_id": config["model_id"], "revision": config["revision"], "weights": config["checkpoint_sha256"],
                "archive": config["audio_archive_sha256"], "manifest": config["manifest_sha256"],
                "policy": "unpadded-single-no-forward-mask-f32-mean-f16", "sample_rate_hz": 16000,
                "shape": [len(rows), 13, 768], "ids": [r.utterance_id for r in rows], "valid_frames": frames.tolist(),
                "arrays": arrays, "device": "cpu", "torch": torch.__version__, "transformers": version("transformers")}
    write_json({"identity": identity, "fingerprint": digest(identity), "protocol_commit": PROTOCOL_COMMIT,
                **provenance, **audit, "extraction_seconds": time.monotonic() - start, "smoke_seconds": smoke_seconds,
                "smoke_ids": [rows[i].utterance_id for i in smoke], "forward_count": len(order)}, CACHE / "metadata.json")
    print("Validated immutable cache:", validate_cache(config, rows)["fingerprint"])


if __name__ == "__main__":
    extract()
