"""Model-free check of the real engine's reference conversion at the upstream API boundary."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_real_engine_passes_rgb_reference_then_none(monkeypatch):
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    spec = importlib.util.spec_from_file_location("reference_engine_test", runtime / "joyai_engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.syspath_prepend(str(runtime))
    # No CUDA/model load: stop exactly where the real engine calls the upstream session API.
    class ReachedSession(Exception):
        pass

    seen = []

    def create(**kw):
        seen.append(kw)
        raise ReachedSession()

    engine = module.Engine.__new__(module.Engine)
    engine.long, engine.short = 840, 480
    engine.StreamingSettings = SimpleNamespace
    engine.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None))
    engine.runtime = SimpleNamespace(graph_runners={}, create_v2v_session=create)
    ref = np.arange(96 * 64 * 3, dtype=np.uint8).reshape(96, 64, 3)
    job = dict(orientation="landscape", height=64, width=96, prompt="replace character", seed=42,
               num_inference_steps=2, max_temporal_ids=8)
    for value in (ref, None):
        with pytest.raises(ReachedSession):
            engine.run(job, np.zeros((1, 64, 96, 3), dtype=np.uint8), value,
                       should_cancel=lambda: False, on_progress=lambda *args: None)
    assert seen[0]["ref_image"].mode == "RGB"
    assert seen[0]["ref_image"].size == (64, 96)
    assert np.array_equal(np.asarray(seen[0]["ref_image"]), ref)
    assert seen[1]["ref_image"] is None
    assert seen[0]["prompt"] == job["prompt"]
