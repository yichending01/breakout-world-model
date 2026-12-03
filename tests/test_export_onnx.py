"""The exported ONNX file must do what WorldModel.step does. Skipped unless onnx and onnxruntime are installed."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

from wm import world
from page import export_onnx
from wm.env import NOOP
from wm.dataset import CONTEXT
from wm.train_autoencoder import load_autoencoder
from wm.unet import UNet


@pytest.fixture(scope="module")
def latent_model(encoded_dataset):
    _, autoencoder_path, info = encoded_dataset
    autoencoder, _ = load_autoencoder(autoencoder_path)
    torch.manual_seed(0)
    return world.WorldModel(UNet(20, 4, 64, 256).eval(), autoencoder.requires_grad_(False), info["spread"])


@pytest.fixture(scope="module")
def exported(latent_model, tmp_path_factory):
    """(session, start window): the small model exported and opened with onnxruntime."""
    torch.manual_seed(1)
    start_frames = np.random.default_rng(0).integers(0, 256, size=(CONTEXT, 64, 64, 3), dtype=np.uint8)
    window, frame = export_onnx.start_of_game(latent_model, start_frames)
    assert window.shape == (1, CONTEXT, 4, 16, 16) and frame.shape == (64, 64, 3)
    assert np.array_equal(frame, start_frames[-1])
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export_onnx.export_step(latent_model, window, path)
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]), window.numpy()


def step(session, window, action=NOOP):
    actions = np.full((1, CONTEXT), action, dtype=np.int64)
    return session.run(None, {"window": window, "actions": actions})


def test_the_file_takes_a_window_and_actions_and_gives_a_frame_and_a_window(exported):
    session, window = exported
    assert [i.name for i in session.get_inputs()] == ["window", "actions"]
    assert [o.name for o in session.get_outputs()] == ["frame", "next_window"]
    frame, next_window = step(session, window)
    assert frame.shape == (1, 3, 64, 64) and frame.dtype == np.float32
    assert next_window.shape == window.shape and next_window.dtype == np.float32


def test_the_next_window_drops_the_oldest_latent_and_keeps_the_rest(exported):
    session, window = exported
    _, next_window = step(session, window)
    np.testing.assert_array_equal(next_window[:, :-1], window[:, 1:])
    assert not np.array_equal(next_window[:, -1], window[:, -1])


def test_the_frame_is_the_new_latent_decoded(exported, latent_model):
    session, window = exported
    frame, next_window = step(session, window)
    decoded = latent_model.to_frames(torch.from_numpy(next_window[:, -1])).numpy()
    np.testing.assert_allclose(frame, decoded, atol=1e-4)


def test_every_call_draws_new_static(exported):
    session, window = exported
    first, _ = step(session, window)
    second, _ = step(session, window)
    assert not np.allclose(first, second)


def test_the_action_reaches_the_exported_model(exported):
    session, window = exported
    # Static differs between calls, so compare averages over several calls for two different actions.
    def mean_frame(action):
        return np.mean([step(session, window, action)[0] for _ in range(6)], axis=0)

    same = np.abs(mean_frame(0) - mean_frame(0)).mean()
    different = np.abs(mean_frame(0) - mean_frame(3)).mean()
    assert different > same


def test_the_onnx_game_starts_from_the_saved_window_and_shifts_its_actions(exported, latent_model, tmp_path):
    session, window = exported
    # Lay out a folder as export() would, around the model already exported.
    import shutil

    shutil.copy(session._model_path, tmp_path / export_onnx.MODEL_FILE)
    window.astype("<f4").tofile(tmp_path / export_onnx.WINDOW_FILE)
    (tmp_path / export_onnx.INFO_FILE).write_text(json.dumps({
        "model": export_onnx.MODEL_FILE, "start_window": export_onnx.WINDOW_FILE, "window_shape": list(window.shape), "context": CONTEXT}))
    game = export_onnx.OnnxGame(tmp_path)
    np.testing.assert_array_equal(game.window, window)
    image = game.step(2)
    assert image.shape == (64, 64, 3) and image.dtype == np.uint8
    assert game.actions.tolist() == [[NOOP, NOOP, NOOP, 2]]
    game.step(3)
    assert game.actions.tolist() == [[NOOP, NOOP, 2, 3]]
    game.reset()
    np.testing.assert_array_equal(game.window, window)
    assert game.actions.tolist() == [[NOOP] * CONTEXT]
