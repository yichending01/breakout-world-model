import pytest

from wm.collect import collect

# 400 emulator frames = 100 steps per episode, so a short collection crosses
# several episode boundaries, all of them truncations.
SHORT_EPISODE_FRAMES = 400
SEED = 3


@pytest.fixture(scope="session")
def short_dataset(tmp_path_factory):
    """1,000 frames collected with forced 100-step episodes."""
    path = tmp_path_factory.mktemp("short")
    collect(path, 1000, seed=SEED, max_frames_per_episode=SHORT_EPISODE_FRAMES)
    return path


@pytest.fixture(scope="session")
def natural_dataset(tmp_path_factory):
    """6,000 frames with normal episodes, which end by losing all lives."""
    path = tmp_path_factory.mktemp("natural")
    collect(path, 6000, seed=SEED)
    return path
