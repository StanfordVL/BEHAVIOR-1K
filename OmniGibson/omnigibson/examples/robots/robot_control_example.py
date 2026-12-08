"""
Example script demo'ing robot control.

Options for random actions, as well as selection of robot action space
"""

import numpy as np
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.render_backends import RENDER_BACKENDS
from omnigibson.robots import REGISTERED_ROBOTS
from omnigibson.utils.ui_utils import KeyboardRobotController, choose_from_options

CONTROL_MODES = dict(
    random="Use autonomous random actions (default)",
    teleop="Use keyboard control",
)

SCENES = dict(
    Rs_int="Realistic interactive home environment (default)",
    empty="Empty environment with no objects",
)

# Don't use GPU dynamics for performance boost
gm.USE_GPU_DYNAMICS = False


def _rgb_frames(obs, name="Camera"):
    """Yield named CPU camera images from nested observations as they are requested."""
    if isinstance(obs, dict):
        if "rgb" in obs:
            rgb = obs["rgb"]
            # Robot sensor names use robot:link:sensor_type:index. Show the link name in the dock.
            parts = name.split(":")
            label = parts[1].replace("_", " ").title() if len(parts) == 4 else name
            yield label, rgb.cpu().numpy() if isinstance(rgb, th.Tensor) else np.asarray(rgb)
            return
        for key, value in obs.items():
            yield from _rgb_frames(value, name=key)
    if isinstance(obs, (list, tuple)):
        for value in obs:
            yield from _rgb_frames(value, name=name)


def choose_controllers(robot, random_selection=False):
    """
    For a given robot, iterates over all components of the robot, and returns the requested controller type for each
    component.

    :param robot: BaseRobot, robot class from which to infer relevant valid controller options
    :param random_selection: bool, if the selection is random (for automatic demo execution). Default False

    :return dict: Mapping from individual robot component (e.g.: base, arm, etc.) to selected controller names
    """
    # Create new dict to store responses from user
    controller_choices = dict()

    # Grab the default controller config so we have the registry of all possible controller options
    default_config = robot._default_controller_config

    # Iterate over all components in robot
    controller_names = robot.controller_order
    for controller_name in controller_names:
        controller_options = default_config[controller_name]
        # Select controller
        options = list(sorted(controller_options.keys()))
        choice = choose_from_options(
            options=options,
            name=f"{controller_name} controller",
            random_selection=random_selection,
        )

        # Add to user responses
        controller_choices[controller_name] = choice

    return controller_choices


def main(
    random_selection=False,
    headless=False,
    short_exec=False,
    quickstart=False,
):
    """Choose a robot, controllers, and scene for keyboard control or random actions.

    Headless runs use random actions.
    """
    og.log.info(f"Demo {__file__}\n    " + "*" * 80 + "\n    Description:\n" + main.__doc__ + "*" * 80)

    backend_type = RENDER_BACKENDS[gm.RENDER_BACKEND]
    captures_rgb = backend_type.supports_camera_capture
    headless = headless or gm.HEADLESS

    # Choose scene to load
    scene_model = "Rs_int"
    if not quickstart:
        scene_model = choose_from_options(options=SCENES, name="scene", random_selection=random_selection)

    # Choose robot to create
    robot_name = "fetch"
    if not quickstart:
        robot_name = choose_from_options(
            options=list(sorted(REGISTERED_ROBOTS)), name="robot", random_selection=random_selection
        )

    scene_cfg = dict()
    if scene_model == "empty":
        scene_cfg["type"] = "Scene"
    else:
        scene_cfg["type"] = "InteractiveTraversableScene"
        scene_cfg["scene_model"] = scene_model

    # Add the robot we want to load
    robot0_cfg = dict()
    robot0_cfg["model"] = robot_name
    robot0_cfg["obs_modalities"] = ["rgb"] if captures_rgb else []
    robot0_cfg["action_type"] = "continuous"
    robot0_cfg["action_normalize"] = True

    # Compile config
    cfg = dict(scene=scene_cfg, robots=[robot0_cfg])
    if gm.PHYSICS_BACKEND == "newton":
        cfg["env"] = {"device": "cuda:0"}

    # Create the environment
    env = og.Environment(configs=cfg)

    # Choose robot controller to use
    robot = env.scene.robots[0]
    controller_choices = {
        "base": "DifferentialDriveController",
        "arm_0": "InverseKinematicsController",
        "gripper_0": "MultiFingerGripperController",
        "camera": "JointController",
    }
    if not quickstart:
        controller_choices = choose_controllers(robot=robot, random_selection=random_selection)

    # Update the robot's controllers
    controller_config = {component: {"name": name} for component, name in controller_choices.items()}
    robot.reload_controllers(controller_config=controller_config)

    # Because the controllers have been updated, we need to update the initial state so the correct controller state
    # is preserved
    env.scene.update_initial_file()

    # Update the simulator's viewer camera's pose so it points towards the robot.
    if og.sim.viewer_camera is not None:
        og.sim.viewer_camera.set_position_orientation(
            position=th.tensor([1.46949, -3.97358, 2.21529]),
            orientation=th.tensor([0.56829048, 0.09569975, 0.13571846, 0.80589577]),
        )

    # Reset environment and robot
    env.reset()
    robot.reset()

    backend = og.sim.render_backend
    window = None if headless else backend.viewer_window
    has_window = not headless and (backend.supports_viewport or window is not None)
    if not has_window or random_selection:
        control_mode = "random"
    elif quickstart:
        control_mode = "teleop"
    else:
        control_mode = choose_from_options(options=CONTROL_MODES, name="control mode")

    action_generator = None
    if has_window:
        action_generator = KeyboardRobotController(robot=robot, window=window)

        # Register custom binding to reset the environment
        action_generator.register_custom_keymapping(
            key="R",
            description="Reset the robot",
            callback_fn=lambda: env.reset(),
        )

    # Print out relevant keyboard info if using keyboard teleop
    if control_mode == "teleop":
        action_generator.print_keyboard_teleop_info()

    # Other helpful user info
    print("Running demo.")
    if has_window:
        print("Press ESC to quit")

    # Loop control until user quits
    max_steps = -1 if not short_exec else 100
    step = 0

    random_action = None
    while step != max_steps:
        if control_mode == "random":
            # Sample new random action every 30 steps
            if step % 30 == 0:
                random_action = (th.rand(robot.action_dim, device=og.sim.device) * 2 - 1) * 0.05
            action = random_action
        else:
            action = action_generator.get_teleop_action()

        obs, *_ = env.step(action=action)
        if has_window:
            backend.set_viewer_camera_frames(named_frames=_rgb_frames(obs))
        step += 1

    # Always shut down the environment cleanly at the end
    og.shutdown()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Teleoperate a robot in a BEHAVIOR scene.")

    parser.add_argument(
        "--quickstart",
        action="store_true",
        help="Whether the example should be loaded with default settings for a quick start.",
    )
    args = parser.parse_args()
    main(quickstart=args.quickstart)
