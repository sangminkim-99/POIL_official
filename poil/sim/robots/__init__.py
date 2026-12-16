"""Robot configuration factory (Franka Emika Panda)."""

from .base import RobotConfig  # noqa: F401


def get_robot_config(name: str = "panda") -> RobotConfig:
    if name == "panda":
        from .panda import get_config
        return get_config()
    raise ValueError(f"Unknown robot: {name!r}. Available: panda")


def create_controller(name: str, model, data, transport, **kwargs):
    """Create a MuJoCo controller for the Franka Panda arm."""
    if name == "panda":
        from poil.sim.mujoco_panda_controller import MuJoCoPandaController
        return MuJoCoPandaController(model, data, transport, **kwargs)
    raise ValueError(f"Unknown robot: {name!r}. Available: panda")
