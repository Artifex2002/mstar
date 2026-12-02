"""An eager region must open declared handles and commit host state only on success."""

from types import SimpleNamespace

import pytest
import torch

from mstar.engine.accelerator_graph_config import PiecewiseBatchedConfig
from mstar.engine.accelerator_graph_runner import PiecewiseAcceleratorGraphRunner
from mstar.engine.resources import StepRunner
from mstar.engine.state import ArrayStep, Entry, Segment, SubmoduleStep, Value, host
from mstar.engine.state.adapters import StateSetup, node_handles
from mstar.engine.state.host_fields import HostFields


@pytest.mark.parametrize("fail", [False, True])
def test_eager_region_opens_state_closes_on_failure_and_commits_only_success(fail):
    array = Value("flags", nodes={"node"}, layers={0}, entry=Entry({}, host={"sent": bool}))
    fields = HostFields()
    handles = node_handles(SimpleNamespace(declare_state=lambda: [array]), "node", {},
                           setup=StateSetup(host_fields=fields))
    fields.open(7)
    handle = handles["flags"]

    def region(call):
        # The same guard tensor-state operations use: the region's declaration must be open.
        handle._check_open("region")
        assert call.engine_inputs.step.ctx.request_ids == (7,)
        assert not host(handle, 7, "main", 0)["sent"]
        if fail:
            raise RuntimeError("region failed")
        return {"x": call.static_inputs["x"] + 1}

    config = PiecewiseBatchedConfig(
        capture_fn=region, make_static_inputs=lambda shape: {}, seq_len=1,
        declare_step=lambda ids, spans: SubmoduleStep(
            segments=[Segment(rid, "main", span) for rid, span in zip(ids, spans, strict=True)],
            state={"flags": ArrayStep(host={(7, "main", 0): {"sent": True}})},
        ), capture_batch_sizes=[], eager_fallback=True,
    )
    runner = PiecewiseAcceleratorGraphRunner(
        "region", config, {}, StepRunner({}), torch.device("cpu"), None, 1, state_handles=handles,
    )
    if fail:
        with pytest.raises(RuntimeError, match="region failed"):
            runner.run({"x": torch.zeros(1, 1)}, request_ids=[7])
    else:
        torch.testing.assert_close(runner.run({"x": torch.zeros(1, 1)}, request_ids=[7])["x"], torch.ones(1, 1))
    assert host(handle, 7, "main", 0)["sent"] == (not fail)
    with pytest.raises(ValueError, match="doesn't list the array"):
        handle._check_open("after region")
