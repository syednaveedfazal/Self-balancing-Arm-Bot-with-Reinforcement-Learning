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
    mujoco.mj_step(model, data)
    end_pitch = data.qpos[0]
    assert end_pitch > start_pitch, f"Pendulum did not fall: start={start_pitch}, end={end_pitch}"
