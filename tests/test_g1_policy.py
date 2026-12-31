import mujoco
import numpy as np
import pytest

from sumo import MODEL_PATH

DEFAULT_JOINT_POS = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)


def run_sim_g1(model, data, x0, controls):
    from g1_extensions import sim_g1

    states = [x0]
    action = np.zeros(29, dtype=np.float32)
    for command in controls:
        action = sim_g1(model, data, states[-1], command, action)
        states.append(np.concatenate([data.qpos, data.qvel]))
    return np.array(states)


def run_rollout(model, data, x0, controls):
    from g1_extensions import G1Rollout

    states, _ = G1Rollout(cutoff_time=60.0).rollout([model], [data], x0[None], controls[None])
    return states[0]


@pytest.mark.g1_extensions
@pytest.mark.parametrize("run", [run_sim_g1, run_rollout])
@pytest.mark.parametrize("heading_deg", [0, 90, 180])
def test_g1_turns_without_falling_from_any_heading(heading_deg, run):
    """The policy sees the base velocities in the body frame, so the heading in the world must not matter."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH / "xml" / "g1" / "g1.xml"))
    half = np.deg2rad(heading_deg) / 2
    x0 = np.zeros(model.nq + model.nv)
    x0[2] = 0.76
    x0[3:7] = [np.cos(half), 0, 0, np.sin(half)]
    x0[7:36] = DEFAULT_JOINT_POS
    controls = np.zeros((round(5.0 / model.opt.timestep), 17))
    controls[:, 2] = 0.5  # rad/s

    states = run(model, mujoco.MjData(model), x0, controls)

    w, x, y, z = states[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    assert states[:, 2].min() > 0.6, "fell"
    assert np.rad2deg(yaw[-1] - yaw[0]) > 45
