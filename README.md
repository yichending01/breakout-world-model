# A Tiny Breakout World Model

### [Read the blog post and play it in your browser →](https://yichending01.github.io/breakout-world-model/)

![A scripted player playing Breakout inside the model](docs/media/play_latent_448.gif)

A tiny action-conditioned diffusion world model of Atari Breakout. It builds on [DIAMOND](https://arxiv.org/abs/2405.12399), applied to a single game and trained on a laptop GPU. It takes the last 4 frames and button presses and generates the next 64×64 frame; fed its own frames back, it becomes a playable game. There are two versions: one generates pixels, the other generates the latents of a small autoencoder. The blog post compares them.

## Play it

The quickest way is [the blog post](https://yichending01.github.io/breakout-world-model/), which runs the latent version in the browser. To play on your own machine:

1. Install Python 3.12, then:

   ```bash
   pip install -r requirements.txt
   ```

   For training, install PyTorch for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/) first.

2. Download the weights from the [releases page](https://github.com/yichending01/breakout-world-model/releases): `breakout_world_model_latent_500k.pt` (latent version, 15 MB, includes its autoencoder) or `breakout_world_model_500k.pt` (pixel version, 13 MB).
3. Play:

   ```bash
   python -m wm.play --checkpoint breakout_world_model_latent_500k.pt
   ```

Arrow keys or A and D move the paddle, space fires, R restarts, Esc quits. The game starts with no ball, so press space first. The model has no idea of lives or of the game ending: after a lost ball, press space again. Add `--auto` to watch a scripted player, or `--record play.gif` to save the game.

## Reproduce it

Collect the training games and the unseen games used for evaluation:

```bash
python -m wm.data.collect --frames 300000 --out data/breakout --seed 0
python -m wm.data.collect --frames 60000 --out data/breakout_heldout --seed 1
```

Train the pixel version (about 12 hours on an RTX 3070 Ti laptop GPU):

```bash
python -m wm.train --run pixel --updates 500000
```

Train the latent version: the autoencoder, then the dataset encoded to latents, then the diffusion model (about 5.5 hours in all):

```bash
python -m wm.train_autoencoder --run ae --hidden-channels 128 --updates 40000 --check-data data/breakout_heldout
python -m wm.data.encode_dataset --autoencoder checkpoints/ae/latest.pt --data data/breakout
python -m wm.train --run latent --latents ae --rollout-every 0 --updates 500000
```

The released pixel model was trained in two halves, with weight averaging switched on for the second; the command above averages from the start.

Each check prints its result and saves it next to the checkpoint. They take either version's checkpoint:

```bash
python -m wm.checks.action_swap   --checkpoint checkpoints/latent/latest.pt --data data/breakout_heldout              # paddle test
python -m wm.checks.serve_test    --checkpoint checkpoints/latent/latest.pt --data data/breakout_heldout --windows 200  # serve test
python -m wm.checks.ball_survival --checkpoint checkpoints/latent/latest.pt --data data/breakout_heldout --every-step  # tracking the ball
python -m wm.checks.time_frames   --checkpoint checkpoints/latent/latest.pt                                           # speed; add --device cpu
```

The tests in "Diagnosing the Drift":

```bash
python -m wm.checks.one_step_ball --pixel checkpoints/pixel/latest.pt --latent checkpoints/latent/latest.pt --data data/breakout_heldout
python -m wm.checks.latent_noise --latent checkpoints/latent/latest.pt --data data/breakout_heldout --scales 1 4
python -m wm.checks.ball_survival --checkpoint checkpoints/latent/latest.pt --data data/breakout_heldout --feedback tidied   # rounding test
```

`python -m pytest` runs the tests. A few need a GPU and are skipped without one.

## What is in the repository

| Where | What it holds |
| --- | --- |
| `wm/` | The model and its training: the U-Net, EDM loss, sampler, rollout loop, autoencoder, latent scaling, and the two training loops |
| `wm/data/` | Collecting games with the scripted player, and encoding frames into latents |
| `wm/checks/` | The evaluation behind every number in the blog post, and the ball and paddle detectors |
| `wm/tools/` | Checkpoint averaging and export, GIF and image-grid writers |
| `page/` | The blog post's figures, charts and diagrams, and the export of the latent model to ONNX for the browser |
| `docs/` | The blog post, served by GitHub Pages, and the model it plays |
| `tests/` | Tests for all of the above |

The diffusion model follows DIAMOND ([Alonso et al., 2024](https://arxiv.org/abs/2405.12399)), with the EDM formulation ([Karras et al., 2022](https://arxiv.org/abs/2206.00364)). The latent version runs the same model on the latents of an autoencoder trained for this project. Breakout runs on the [Arcade Learning Environment](https://ale.farama.org/).
