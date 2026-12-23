"""Contact capacity and ordered reduction across Newton graph replays."""

from types import SimpleNamespace

import pytest
import torch as th
import warp as wp

from omnigibson.macros import gm
from omnigibson.physics_backends.newton.contact import ContactSnapshots
from omnigibson.physics_backends.newton_backend import NewtonBackend, _NewtonRigidContactView


def test_partial_frame_clamps_contacts_before_computing_offsets():
    backend = NewtonBackend(SimpleNamespace(device="cpu"))
    backend._model = SimpleNamespace(body_count=2, shape_body=wp.array([0, 1], dtype=wp.int32, device="cpu"))
    backend._contact_snaps = ContactSnapshots(
        generation=0,
        body_q=th.empty(3, 2, 7),
        count=th.tensor([3, 0, 1]),  # The first slot only has room for two contacts.
        shape0=th.tensor([[0, 1], [0, 0], [1, 0]]),
        shape1=th.tensor([[1, 0], [0, 0], [0, 1]]),
        force=th.arange(18, dtype=th.float32).view(3, 2, 3),
    )
    views = [_NewtonRigidContactView(backend, [i], [i], [1 - i], [1 - i], 2) for i in (0, 1)]
    backend.read_snapshot_counts()
    result = backend.snapshot_contact_results([2, 0], views, "matrix")
    expected = th.tensor([[-12, -13, -14], [-3, -3, -3]], dtype=th.float32)
    assert th.equal(result[id(views[0])][:, 0, 0], expected)
    assert th.equal(result[id(views[1])][:, 0, 0], -expected)


@pytest.mark.skipif(not th.cuda.is_available() or not gm.USE_NEWTON_STEP_GRAPH, reason="requires CUDA graphs")
def test_contact_graph_rebinds_views_and_preserves_reduction_order():
    with wp.ScopedDevice("cuda:0"):
        backend = NewtonBackend(SimpleNamespace(device="cuda:0"))
        backend._model = SimpleNamespace(body_count=2, shape_body=wp.array([0, 1, -1], dtype=wp.int32))
        rng = th.Generator(device="cuda").manual_seed(25)
        poses = th.randn(2, 2, 7, generator=rng, device="cuda")
        count = th.empty(2, dtype=th.int32, device="cuda")
        backend._contact_snaps = ContactSnapshots(
            generation=0,
            body_q=poses,
            count=count,
            shape0=th.randint(-1, 2, (2, 33), generator=rng, dtype=th.int32, device="cuda"),
            shape1=th.randint(-1, 2, (2, 33), generator=rng, dtype=th.int32, device="cuda"),
            force=th.randn(2, 33, 3, generator=rng, device="cuda"),
        )
        for rows in ([0, 1], [1, 0]):
            view = _NewtonRigidContactView(backend, rows, rows, rows, rows, 33)
            indices = th.tensor(rows, device="cuda")
            bodies = SimpleNamespace(count=2, _body_indices=indices, _refresh_if_stale=lambda: None)
            api = SimpleNamespace(
                _N_STEPS_GPU=object(),
                _CONTACT_VIEW={0: view},
                _RIGID_BODY_VIEW={0: bodies},
                _PENDING_IMPULSES_WP={0: wp.empty((2, 2, 2, 3))},
                _PENDING_NET_FORCES_WP={0: wp.empty((2, 2, 3))},
                _PENDING_TRANSFORMS_WP={0: wp.empty((2, 2, 7))},
            )
            for counts in ([0, 34], [31, 0]):
                count.copy_(th.tensor(counts))
                wp.synchronize()
                assert backend.write_contact_snapshots([0, 1], api)
                wp.synchronize()
                backend.read_snapshot_counts()
                for kind, output in (("matrix", api._PENDING_IMPULSES_WP), ("net", api._PENDING_NET_FORCES_WP)):
                    ref = backend.snapshot_contact_results([0, 1], [view], kind)[id(view)]
                    assert th.equal(wp.to_torch(output[0]).view(th.int32), ref.view(th.int32))
                assert th.equal(wp.to_torch(api._PENDING_TRANSFORMS_WP[0]), poses[:, indices])
