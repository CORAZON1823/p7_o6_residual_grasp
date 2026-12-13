"""从两条物理记录在 MuJoCo 中逐帧重绘，输出同步的 13 秒对照录像。"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco as mj
import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from residual_env import FPS, N, GraspEnv, OUT


def video(left, right, trial, output, labels=("OPEN LOOP", "RESIDUAL RL")):
    np.testing.assert_allclose(
        left["full_qpos"][0], right["full_qpos"][0], atol=1e-9, rtol=0
    )
    env = GraspEnv()
    model, data = env.model, env.data
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.23, 0, 0.92]
    cam.distance = 1.3
    cam.azimuth = 145
    cam.elevation = -18
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")
    )
    font, small = [ImageFont.truetype(font_path, s) for s in (22, 17)]
    writer = ffmpeg.write_frames(
        str(output),
        (1280, 592),
        fps=FPS // 2,
        codec="libx264",
        quality=8,
        pix_fmt_out="yuv420p",
        macro_block_size=16,
    )
    writer.send(None)
    try:
        with mj.Renderer(model, height=480, width=640) as renderer:
            for i in range(0, N - 1, 2):
                frame = Image.new("RGB", (1280, 592), "#101e2c")
                draw = ImageDraw.Draw(frame)
                for side, trace in enumerate((left, right)):
                    data.qpos[:] = trace["full_qpos"][i]
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    frame.paste(Image.fromarray(renderer.render()), (640 * side, 60))
                    x = side * 640 + 18
                    color = ("#ffb899", "#65e3c1")[side]
                    dz = 100 * (trace["object_pose"][i, 2] - trace["object_pose"][0, 2])
                    draw.text((x, 16), labels[side], font=font, fill=color)
                    draw.text(
                        (x + 278, 18), f"Lift {dz:+5.1f} cm", font=small, fill="white"
                    )
                    forces = trace["hand_normal_force"][i]
                    draw.text(
                        (x + 452, 18),
                        "L / R  "
                        + " / ".join("ON" if v > 0.05 else "--" for v in forces),
                        font=small,
                        fill=color,
                    )
                draw.line((640, 0, 640, 540), fill="#101e2c", width=3)
                stage = (
                    "REACH"
                    if i < 180
                    else "CLOSE"
                    if i < 240
                    else "GRIP"
                    if i < 300
                    else "LIFT"
                    if i < 360
                    else "HOLD"
                )
                draw.text(
                    (18, 555),
                    f"P7 + O6    |    seed {trial['seed']}    |    X {100 * trial['x_m']:+.2f} cm   Y {100 * trial['y_m']:+.2f} cm   yaw {trial['yaw_deg']:+.1f}°",
                    font=small,
                    fill="white",
                )
                draw.text(
                    (984, 555),
                    f"{stage}     {i / FPS:4.1f} / 13.0 s",
                    font=small,
                    fill="white",
                )
                writer.send(frame.tobytes())
    finally:
        writer.close()
    print(output, flush=True)


if __name__ == "__main__":
    import json

    base = OUT / "episodes"
    trial = json.loads((base / "prior/metadata.json").read_text())["trial"]
    with (
        np.load(base / "prior/telemetry.npz") as a,
        np.load(base / "rl/telemetry.npz") as b,
    ):
        video(dict(a), dict(b), trial, OUT / "04_抓取对比.mp4")
