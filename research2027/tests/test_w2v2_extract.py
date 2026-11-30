from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mockingbird2027.analysis.erasure import LEACE
from mockingbird2027.analysis.m3 import sha256_file
from mockingbird2027.data.manifest import write_json
from mockingbird2027.models import w2v2


class FixtureModel(torch.nn.Module):
    def _get_feat_extract_output_lengths(self, n):
        return n // 2

    def forward(self, *, input_values, output_hidden_states, return_dict):
        assert output_hidden_states and return_dict and input_values.shape == (1, 6)
        state = torch.arange(3, dtype=torch.float32).reshape(1, 3, 1).expand(1, 3, 768)
        return SimpleNamespace(hidden_states=[state + i for i in range(13)])


def test_single_utterance_pooling_uses_real_frames_and_no_forward_mask():
    def processor(wave, **kwargs):
        assert kwargs["padding"] is False and kwargs["return_attention_mask"] is False
        return {"input_values": torch.as_tensor(wave).unsqueeze(0)}
    model = FixtureModel().eval()
    values, frames = w2v2.pooled(np.ones(6, dtype=np.float32), processor, model)
    assert frames == 3 and values.shape == (13, 768) and values.dtype == np.float16
    np.testing.assert_array_equal(values[:, 0], np.arange(1, 14))
    with pytest.raises(ValueError, match="unfrozen"):
        w2v2.pooled(np.ones(6), processor, model.train())


def test_checkpoint_coverage_disallows_missing_mismatched_or_extra_weights():
    model = torch.nn.Linear(3, 2)
    state = {"wav2vec2." + k: v.clone() for k, v in model.state_dict().items()}
    state.update({k: torch.zeros(1) for k in w2v2.HEAD_KEYS})
    assert w2v2.check_backbone(state, model)["backbone_tensors_verified"] == 2
    with pytest.raises(ValueError, match="head tensor"):
        w2v2.check_backbone({**state, "ctc.weight": torch.ones(3)}, model)
    with pytest.raises(ValueError, match="backbone"):
        w2v2.check_backbone({k: v for k, v in state.items() if k != "wav2vec2.bias"}, model)
    state["wav2vec2.weight"] += 1
    with pytest.raises(ValueError, match="backbone"):
        w2v2.check_backbone(state, model)


def test_validated_cache_reused_without_model_and_wrong_identity_rejected(tmp_path, monkeypatch):
    rows = [SimpleNamespace(utterance_id="a"), SimpleNamespace(utterance_id="b")]
    config = {"revision": "pinned", "model_id": "test", "checkpoint_sha256": {}, "manifest_sha256": "m",
              "audio_archive_sha256": "source"}
    identity = {"ids": ["a", "b"], "valid_frames": [2, 3], "arrays": {}, "manifest": "m", "archive": "source",
                "model_id": "test", "weights": {}, "revision": "pinned", "policy": "unpadded-single-no-forward-mask-f32-mean-f16"}
    for i in range(13):
        f = tmp_path / f"layer_{i:02d}.npy"
        np.save(f, np.zeros((2, 768), dtype=np.float16))
        identity["arrays"][f.name] = sha256_file(f)
    write_json({"identity": identity, "fingerprint": w2v2.digest(identity)}, tmp_path / "metadata.json")
    monkeypatch.setattr(w2v2, "CACHE", tmp_path)
    monkeypatch.setattr(w2v2, "protocol", lambda: config)
    monkeypatch.setattr(w2v2, "metadata", lambda _: (rows, {}, {}))
    monkeypatch.setattr(w2v2, "runtime", lambda _: pytest.fail("valid cache must not reload the model"))
    w2v2.extract()
    with pytest.raises(ValueError, match="bound"):
        w2v2.validate_cache({**config, "revision": "wrong"}, rows)
    with pytest.raises(ValueError, match="bound"):
        w2v2.validate_cache(config, rows[::-1])
    with (tmp_path / "layer_00.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        w2v2.validate_cache(config, rows)


@pytest.mark.parametrize("singular", [False, True])
def test_leace_matches_independent_binary_constrained_solution(singular):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 5))
    if singular:
        x[:, 4] = x[:, 0] + x[:, 1]
    label = (x[:, 2] + rng.normal(size=len(x)) > 0).astype(float)
    centered = x - x.mean(axis=0)
    # Binary Lagrange-multiplier solution, using a design-matrix SVD, not the eraser's whitening code.
    s = centered.T @ (label - label.mean()) / len(x)
    pinv = np.linalg.pinv(centered, rcond=1e-5)
    dual = len(x) * pinv @ (pinv.T @ s)
    other = rng.normal(size=(13, 5))
    expected = other - np.outer((other - x.mean(axis=0)) @ dual / (s @ dual), s)
    np.testing.assert_allclose(LEACE().fit(x, label).transform(other), expected, atol=1e-9, rtol=1e-9)
