"""Collect Breakout frames with the mixed policy.

    python -m wm.data.collect --frames 300000 --out data/breakout

Writes these arrays, all of length N, plus meta.json:

    frames.npy           (N, 64, 64, 3) uint8   RGB
    actions.npy          (N,)           uint8   action taken after seeing frames[i]
    episode_ids.npy      (N,)           int32   which episode frames[i] belongs to
    ball_xy.npy          (N, 2)         int16   ball top-left on the raw screen, -1 if none
    bricks_cleared.npy   (N,)           int16   bricks broken so far in this episode
    skilled_episode.npy  (N,)           bool    frame comes from a mostly-tracking episode

Alignment: within an episode, actions[i] is the action that turned frames[i]
into frames[i + 1]. The last frame of an episode has no following frame; its
action is a placeholder (0) and must not be used. Window sampling in
wm.dataset never uses it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wm.checks.ball import detect_ball
from wm.env import ENV_ID, FRAME_SIZE, NUM_ACTIONS, ball_position, make_env, resize_frame
from wm.data.policy import MixedPolicy

ARRAY_NAMES = ("frames", "actions", "episode_ids", "ball_xy", "bricks_cleared", "skilled_episode")


def collect(
    out_dir: str | Path,
    num_frames: int,
    seed: int = 0,
    random_fraction: float = 0.65,
    max_frames_per_episode: int | None = None,
    overwrite: bool = False,
    skilled_episode_fraction: float = 0.25,
) -> dict:
    out_dir = Path(out_dir)
    if (out_dir / "frames.npy").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a dataset; pass overwrite=True / --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Memory-mapped so frames go straight to disk instead of filling RAM.
    frames = np.lib.format.open_memmap(
        out_dir / "frames.npy", mode="w+", dtype=np.uint8, shape=(num_frames, FRAME_SIZE, FRAME_SIZE, 3)
    )
    actions = np.zeros(num_frames, dtype=np.uint8)
    episode_ids = np.zeros(num_frames, dtype=np.int32)
    ball_xy = np.full((num_frames, 2), -1, dtype=np.int16)
    bricks_cleared = np.zeros(num_frames, dtype=np.int16)
    skilled_episode = np.zeros(num_frames, dtype=bool)

    env = make_env(max_frames_per_episode)
    policy = MixedPolicy(
        np.random.default_rng(seed),
        random_fraction=random_fraction,
        skilled_episode_fraction=skilled_episode_fraction,
    )
    bricks = 0

    def store(index: int, raw: np.ndarray, episode: int) -> None:
        frames[index] = resize_frame(raw)
        episode_ids[index] = episode
        bricks_cleared[index] = bricks
        skilled_episode[index] = policy.episode_is_skilled
        ball = ball_position(env)
        if ball is not None:
            ball_xy[index] = ball

    start = time.perf_counter()
    raw, _ = env.reset(seed=seed)
    policy.reset()
    episode, i, random_steps = 0, 0, 0
    random_flags = np.zeros(num_frames, dtype=bool)
    while i < num_frames:
        store(i, raw, episode)
        action = policy.act(env, raw)
        actions[i] = action
        random_steps += policy.last_action_was_random
        random_flags[i] = policy.last_action_was_random
        raw, reward, terminated, truncated, _ = env.step(action)
        bricks += reward > 0  # every brick gives a positive reward
        i += 1
        if terminated or truncated:
            if i < num_frames:
                store(i, raw, episode)  # final frame of the episode; action stays 0
                i += 1
            raw, _ = env.reset()
            policy.reset()
            episode += 1
            bricks = 0
    env.close()
    seconds = time.perf_counter() - start

    frames.flush()
    np.save(out_dir / "actions.npy", actions)
    np.save(out_dir / "episode_ids.npy", episode_ids)
    np.save(out_dir / "ball_xy.npy", ball_xy)
    np.save(out_dir / "bricks_cleared.npy", bricks_cleared)
    np.save(out_dir / "skilled_episode.npy", skilled_episode)

    meta = {
        "env_id": ENV_ID,
        "repeat_action_probability": 0,
        "frame_size": FRAME_SIZE,
        "interpolation": "cv2.INTER_AREA",
        "num_frames": num_frames,
        "num_episodes": int(episode_ids[-1]) + 1,
        "seed": seed,
        "random_segment_fraction": random_fraction,
        "random_step_fraction": round(random_steps / num_frames, 3),
        "skilled_episode_fraction": skilled_episode_fraction,
        "skilled_random_segment_fraction": policy.skilled_random_fraction,
        "skilled_frame_fraction": round(float(skilled_episode.mean()), 3),
        "random_step_fraction_mixed_episodes": _share(random_flags, ~skilled_episode),
        "random_step_fraction_skilled_episodes": _share(random_flags, skilled_episode),
        "random_step_fraction_40_or_more_bricks_cleared": _share(random_flags, bricks_cleared >= 40),
        "max_frames_per_episode": max_frames_per_episode,
        "seconds": round(seconds, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _share(flags: np.ndarray, where: np.ndarray) -> float | None:
    return round(float(flags[where].mean()), 3) if where.any() else None


def summarize(out_dir: str | Path, sample: int = 20000, seed: int = 0) -> dict:
    """Numbers worth reading before training on a dataset."""
    out_dir = Path(out_dir)
    frames = np.load(out_dir / "frames.npy", mmap_mode="r")
    actions = np.load(out_dir / "actions.npy")
    episode_ids = np.load(out_dir / "episode_ids.npy")
    ball_xy = np.load(out_dir / "ball_xy.npy")
    bricks_cleared = np.load(out_dir / "bricks_cleared.npy")
    skilled_episode = np.load(out_dir / "skilled_episode.npy")

    in_play = ball_xy[:, 1] >= 0
    episode_lengths = np.bincount(episode_ids)
    rng = np.random.default_rng(seed)
    idx = np.nonzero(in_play)[0]
    if len(idx) > sample:
        idx = np.sort(rng.choice(idx, size=sample, replace=False))
    detected = sum(detect_ball(np.asarray(frames[j])) is not None for j in idx)

    return {
        "frames": len(frames),
        "episodes": len(episode_lengths),
        "median_episode_length": int(np.median(episode_lengths)),
        "frames_from_skilled_episodes": round(float(skilled_episode.mean()), 3),
        "most_bricks_cleared_in_an_episode": int(bricks_cleared.max()),
        "frames_with_40_60_80_bricks_cleared": [round(float((bricks_cleared >= k).mean()), 3) for k in (40, 60, 80)],
        "action_fractions": [round(float(f), 3) for f in np.bincount(actions, minlength=NUM_ACTIONS) / len(actions)],
        "ball_in_play_fraction": round(float(in_play.mean()), 3),
        "detector_finds_ball_when_in_play": round(detected / max(len(idx), 1), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--frames", type=int, default=300_000)
    parser.add_argument("--out", default="data/breakout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-fraction", type=float, default=0.65, help="share of policy segments that are random")
    parser.add_argument("--skilled-episodes", type=float, default=0.25, help="share of episodes that mostly track")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    meta = collect(
        args.out,
        args.frames,
        args.seed,
        args.random_fraction,
        overwrite=args.overwrite,
        skilled_episode_fraction=args.skilled_episodes,
    )
    print(f"Collected {meta['num_frames']} frames, {meta['num_episodes']} episodes, in {meta['seconds']} s -> {args.out}")
    for key, value in summarize(args.out).items():
        print(f"  {key}: {value}")
    for key in (
        "random_step_fraction",
        "random_step_fraction_mixed_episodes",
        "random_step_fraction_skilled_episodes",
        "random_step_fraction_40_or_more_bricks_cleared",
    ):
        print(f"  {key}: {meta[key]}")


if __name__ == "__main__":
    main()
