"""Export one step of a world model to a single ONNX file, for the playable page in docs/.

    pip install onnx onnxruntime      # not in requirements.txt: only this script needs them
    python -m page.export_onnx --checkpoint checkpoints/release/breakout_world_model_latent_500k.pt --out docs/model

What is exported is wm.world.WorldModel.step, traced as it stands: the sampler's three denoising
calls, and for a model of latents the unscaling and the decoder. None of it is rewritten for the
browser. The graph takes

    window   float32  the last 4 frames or latents the model works on: (1, 4, 4, 16, 16) for latents
    actions  int64    (1, 4), the newest last

and returns

    frame        float32 (1, 3, 64, 64) in about [-1, 1]: the picture to show
    next_window  float32, same shape as window: pass it back in with the next actions

The sampler's static becomes a random-number node inside the graph, so every call draws new static.
Feedback is the model's usual one (straight for latents, rounded to 8-bit for frames).

Also written to --out, so the page can start a game the way wm.play does:
    start_window.bin   the window made from the emulator's opening screen, float32 little-endian
    start_frame.png    the newest opening frame, shown before the first step
    model.json         shapes, the four action numbers, steps per second, and where the model came from

With --check (needs onnxruntime) the scripted player of wm.play then plays inside the exported
file, as a test that the file plays the game and not just that it loads.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from wm import world
from wm.dataset import to_model_range, to_uint8
from wm.env import FIRE, LEFT, NOOP, RIGHT
from wm.tools.gif import FPS
from wm.train import CONTEXT

OPSET = 17
MODEL_FILE, WINDOW_FILE, FRAME_FILE, INFO_FILE = "model.onnx", "start_window.bin", "start_frame.png", "model.json"


class Step(torch.nn.Module):
    """model.step as a module, so that it can be traced."""

    def __init__(self, model: world.WorldModel):
        super().__init__()
        self.model = model
        self.unet = model.unet
        self.autoencoder = model.autoencoder

    def forward(self, window: torch.Tensor, actions: torch.Tensor):
        return self.model.step(window, actions)


def export_step(model: world.WorldModel, window: torch.Tensor, path: str | Path) -> None:
    """Trace model.step at batch 1 on `window` (its values do not matter, only its shape) and save it as ONNX."""
    actions = torch.full((1, CONTEXT), NOOP, dtype=torch.long, device=window.device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the tracer warns that shapes become constants, which is what is wanted
        torch.onnx.export(Step(model), (window, actions), str(path), input_names=["window", "actions"],
                          output_names=["frame", "next_window"], opset_version=OPSET, dynamo=False)


def start_of_game(model: world.WorldModel, start_frames: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """The window a game starts from, and the newest opening frame (64, 64, 3) uint8, as wm.play.Game.reset has them."""
    start = to_model_range(torch.from_numpy(start_frames).permute(0, 3, 1, 2))[None]  # (1, 4, 3, 64, 64)
    return model.start(start), start_frames[-1]


def export(checkpoint_path: str | Path, out_dir: str | Path, start_frames: np.ndarray | None = None) -> dict:
    """Write the four files to `out_dir`. Returns what went into model.json."""
    from PIL import Image

    model, checkpoint = world.load_world_model(checkpoint_path, "cpu")
    if start_frames is None:
        from wm.play import opening_frames

        start_frames = opening_frames()
    window, frame = start_of_game(model, start_frames)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    export_step(model, window, out / MODEL_FILE)
    window.numpy().astype("<f4").tofile(out / WINDOW_FILE)
    Image.fromarray(frame).save(out / FRAME_FILE)
    info = {
        "model": MODEL_FILE,
        "start_window": WINDOW_FILE,
        "start_frame": FRAME_FILE,
        "window_shape": list(window.shape),
        "frame_shape": [1, 3, 64, 64],
        "context": CONTEXT,
        "actions": {"noop": NOOP, "fire": FIRE, "right": RIGHT, "left": LEFT},
        "steps_per_second": FPS,
        "kind": "latents" if model.latent else "frames",
        "feedback": model.feedback,
        "update": checkpoint["step"],
        "bytes": (out / MODEL_FILE).stat().st_size,
    }
    (out / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n")
    return info


class OnnxGame:
    """wm.play.Game, but every step runs the exported file with onnxruntime. For --check and the tests."""

    def __init__(self, out_dir: str | Path, threads: int = 1):
        import onnxruntime

        out = Path(out_dir)
        self.info = json.loads((out / INFO_FILE).read_text())
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(out / self.info["model"]), options, providers=["CPUExecutionProvider"])
        self.start = np.fromfile(out / self.info["start_window"], dtype="<f4").reshape(self.info["window_shape"])
        self.reset()

    def reset(self) -> None:
        self.window = self.start.copy()
        self.actions = np.full((1, self.info["context"]), NOOP, dtype=np.int64)

    def step(self, action: int) -> np.ndarray:
        """Take one action; returns the generated frame, (64, 64, 3) uint8."""
        self.actions = np.concatenate([self.actions[:, 1:], [[action]]], axis=1).astype(np.int64)
        frame, self.window = self.session.run(None, {"window": self.window, "actions": self.actions})
        return to_uint8(torch.from_numpy(frame[0])).permute(1, 2, 0).numpy()


def check(out_dir: str | Path, steps: int = 300) -> dict:
    """Let the scripted player play inside the exported file. Returns what it saw."""
    import time

    from wm.checks.ball import detect_ball
    from wm.checks.paddle import find_paddle
    from wm.play import AutoPlayer

    from PIL import Image

    game, player = OnnxGame(out_dir), AutoPlayer()
    frame = np.array(Image.open(Path(out_dir) / game.info["start_frame"]).convert("RGB"))
    with_ball, paddles, fires, times = 0, [], 0, []
    for _ in range(steps):
        action = player.act(frame)
        fires += action == FIRE
        started = time.perf_counter()
        frame = game.step(action)
        times.append(time.perf_counter() - started)
        with_ball += detect_ball(frame) is not None
        paddle = find_paddle(frame)
        if paddle is not None:
            paddles.append(paddle.centre)
    return {"steps": steps, "ball_in_play": with_ball / steps, "paddle_found": len(paddles) / steps,
            "paddle_travel": float(np.ptp(paddles)) if paddles else 0.0, "fires": int(fires),
            "ms_per_step_one_thread": 1000 * float(np.median(times))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="docs/model")
    parser.add_argument("--check", action="store_true", help="then let the scripted player play 300 steps inside the exported file")
    args = parser.parse_args()

    info = export(args.checkpoint, args.out)
    print(f"Exported update {info['update']:,} (a model of {info['kind']}, {info['feedback']} feedback) to {args.out}/{MODEL_FILE}: "
          f"{info['bytes'] / 1e6:.1f} MB, window {tuple(info['window_shape'])}")
    if args.check:
        result = check(args.out)
        print(f"  scripted player, {result['steps']} steps inside the exported file: a ball in play in {result['ball_in_play'] * 100:.0f}% of frames, "
              f"paddle found in {result['paddle_found'] * 100:.0f}% and moved across {result['paddle_travel']:.0f} columns, "
              f"fired {result['fires']} times, {result['ms_per_step_one_thread']:.0f} ms a step on one CPU thread")


if __name__ == "__main__":
    main()
