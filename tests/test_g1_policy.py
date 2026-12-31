import mujoco
import numpy as np
import pytest

from sumo import MODEL_PATH

DEFAULT_JOINT_POS = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)


@pytest.mark.g1_extensions
@pytest.mark.parametrize("heading_deg", [0, 90, 180])
def test_g1_turns_without_falling_from_any_heading(heading_deg):
    """The policy sees the base velocities in the body frame, so the heading in the world must not matter."""
    from g1_extensions import sim_g1

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH / "xml" / "g1" / "g1.xml"))
    data = mujoco.MjData(model)
    half = np.deg2rad(heading_deg) / 2
    data.qpos[2] = 0.76
    data.qpos[3:7] = [np.cos(half), 0, 0, np.sin(half)]
    data.qpos[7:36] = DEFAULT_JOINT_POS

    command = np.zeros(17)
    command[2] = 0.5  # rad/s
    action = np.zeros(29, dtype=np.float32)
    for _ in range(round(5.0 / model.opt.timestep)):
        action = sim_g1(model, data, np.concatenate([data.qpos, data.qvel]), command, action)
        assert data.qpos[2] > 0.6, f"fell after {data.time:.1f} s"
