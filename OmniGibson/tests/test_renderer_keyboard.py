from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.render_backends import RENDER_BACKENDS, kit_backend
from omnigibson.utils.ui_utils import KeyboardRobotController


@pytest.mark.parametrize("renderer", RENDER_BACKENDS)
def test_keyboard_controller_registration(renderer, monkeypatch):
    # Exercise the registration path without launching a simulator or a window.
    if renderer == "warp":
        monkeypatch.setitem(gm, "PHYSICS_BACKEND", "newton")
    backend = RENDER_BACKENDS[renderer]()
    robot = SimpleNamespace(action_dim=0, controllers={}, joints={})
    monkeypatch.setattr(og, "sim", SimpleNamespace(render_backend=backend))
    if renderer == "kit":
        kit = MagicMock()
        monkeypatch.setattr(kit_backend, "lazy", kit)

    controller = KeyboardRobotController(robot)

    if renderer == "kit":
        interface = kit.carb.input.acquire_input_interface.return_value
        interface.subscribe_to_keyboard_events.assert_called_once()
    elif renderer != "none":
        assert backend._keyboard.callback == controller.keyboard_event_handler
