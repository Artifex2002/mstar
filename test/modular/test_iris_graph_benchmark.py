"""A benchmark must reject partial or malformed streamed IRIS rollouts."""

import struct

import pytest

from benchmark.iris_graphs import RolloutResult


def test_complete_rollout_has_timings_counts_and_content_digests():
    result = RolloutResult(2)
    for elapsed in (0.1, 0.2):
        for modality, data in (("video_frame", bytes(12288)), ("scalar", struct.pack("<f", -1)),
                               ("tensor", b"\x00")):
            result.ingest({"modality": modality, "bytes": data}, elapsed)
    out = result.finish(0.3)
    assert out["first_frame_s"] == 0.1
    assert out["frame_gaps_s"] == [0.1]
    assert out["counts"] == {"video_frame": 2, "scalar": 2, "tensor": 2}
    assert len(set(out["sha256"].values())) == 3


@pytest.mark.parametrize("modality,data", [
    ("video_frame", b"short"), ("scalar", struct.pack("<f", 2)),
    ("tensor", b"\x02"), ("other", b"unexpected"),
])
def test_invalid_payloads_are_not_successful_work(modality, data):
    with pytest.raises(ValueError):
        RolloutResult(1).ingest({"modality": modality, "bytes": data}, 0)


def test_missing_outputs_and_server_errors_are_failures():
    with pytest.raises(ValueError, match="Incomplete"):
        RolloutResult(1).finish(0.1)
    with pytest.raises(RuntimeError, match="failed"):
        RolloutResult(1).ingest({"modality": "error", "bytes": b"failed"}, 0)
