from pathlib import Path

import mujoco

MODEL_PATH = Path(__file__).parents[1] / "description" / "mjcf" / "hello_pendulum.xml"


def test_pendulum_has_one_joint() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    assert model.njnt == 1


def test_pendulum_falls_from_tilted_start() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    start_pitch = data.qpos[0]
    for _ in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    assert data.qpos[0] > 2 * start_pitch
