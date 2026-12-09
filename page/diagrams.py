"""The animated diagrams for the write-up in docs/, written as SVG files that animate themselves.

    python -m page.diagrams           # all three, into docs/media/
    python -m page.diagrams layers    # one

    versions      the pixel version and the latent version, one loop each
    layers        the autoencoder before and after its two added layers
    weight        what multiplying the ball's error by 20 does to its share of the loss

Each diagram steps through a few phases and repeats. The animation is CSS inside the SVG, so the file
works as an ordinary <img> (and in the README), and stands still for a reader who has asked for less
motion. The small pictures in the diagrams are real: frames from a game held back from training, and
what the two trained models made from them. They are stored inside the SVG.

Nothing here is the method. The models are run through wm.world, as in the checks.
"""

import argparse
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from wm.env import FIRE, LEFT, NOOP, RIGHT

OUT = Path("docs/media")
WIDTH = 808  # the width of the page's column, so a diagram is shown at the size it is drawn

PAGE, PANEL, KEY = "#0c0d0f", "#131518", "#1b1d21"
INK, SOFT, LINE, EDGE, WIRE, ACCENT = "#e9e7e2", "#a09d96", "#282a2f", "#4a4d55", "#6b6e76", "#ec6d43"
BUTTONS = {NOOP: "none", FIRE: "fire", RIGHT: "right", LEFT: "left"}

STYLE = f"""
  text {{ font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; font-size: 13px; fill: {INK}; }}
  .soft {{ fill: {SOFT}; }} .accent {{ fill: {ACCENT}; }} .small {{ font-size: 11px; }} .head {{ font-weight: 650; letter-spacing: 0.04em; }}
  .mid {{ text-anchor: middle; }} .end {{ text-anchor: end; }} .big {{ font-size: 44px; font-weight: 650; }}
  .box {{ fill: {KEY}; stroke: {EDGE}; stroke-width: 1; }}
  .hot {{ fill: none; stroke: {ACCENT}; stroke-width: 1.6; }}
  .wire {{ fill: none; stroke: {WIRE}; stroke-width: 1.2; }} .wire.on {{ stroke: {ACCENT}; stroke-width: 1.6; }}
  .tip {{ fill: {WIRE}; }} .tip.on {{ fill: {ACCENT}; }}
  .edge {{ fill: none; stroke: {EDGE}; stroke-width: 1; }} .edge.made {{ stroke: {ACCENT}; }}
  .empty {{ fill: none; stroke: {EDGE}; stroke-width: 1; stroke-dasharray: 3 3; }}
  .rule {{ stroke: {LINE}; stroke-width: 1; }}
  image {{ image-rendering: pixelated; }}
"""


# ---- the animation ----

class Anim:
    """An SVG that steps through `phases` states, each lasting `seconds`, and then starts again.

    Every animated element is given a class by `at`, which says how visible it is in each phase. A reader
    who has asked for less motion, or a renderer that does not animate, sees the `poster` phase.
    """

    def __init__(self, height: int, phases: int, seconds: float, label: str, poster: int = 0, width: int = WIDTH):
        self.width, self.height, self.phases, self.seconds, self.label, self.poster = width, height, phases, seconds, label, poster
        self.classes: dict[tuple[float, ...], str] = {}
        self.body: list[str] = []

    def at(self, on, low: float = 0.0) -> str:
        """The class of an element fully visible in the phases `on` (a number or several) and at `low` in the others."""
        on = {on} if isinstance(on, int) else set(on)
        if not on <= set(range(self.phases)):
            raise ValueError(f"phases {sorted(on)} are not all in 0..{self.phases - 1}")
        levels = tuple(1.0 if phase in on else low for phase in range(self.phases))
        return self.classes.setdefault(levels, f"p{len(self.classes)}")

    def add(self, *markup: str) -> None:
        self.body += markup

    def says(self, x: float, y: float, lines: dict, css: str = "soft") -> None:
        """A line of text at (x, y) that changes with the phase. `lines` maps a phase, or a tuple of phases, to its text."""
        for phases, text in lines.items():
            self.add(f'<text x="{x}" y="{y}" class="{css} {self.at(phases)}">{text}</text>')

    def rules(self, still: int | None = None) -> str:
        """The stylesheet. With `still` set, nothing moves and the picture is that phase."""
        out = [STYLE]
        shown = self.poster if still is None else still
        for levels, name in self.classes.items():
            out.append(f"  .{name} {{ opacity: {levels[shown]:g}; }}")
        if still is None:
            # A change takes the first fifth of a phase. What leaves fades in the first half of that and what
            # arrives fades in the second half, so two captions are never on screen at once.
            total, fade = self.phases * self.seconds, 0.2
            at = lambda phase: f"{phase / self.phases * 100:.2f}%"
            for levels, name in self.classes.items():
                stops = [f"0% {{ opacity: {levels[-1]:g}; }}"]
                for phase, level in enumerate(levels):
                    before = levels[phase - 1]
                    if level > before:
                        stops.append(f"{at(phase + fade / 2)} {{ opacity: {before:g}; }}")
                        stops.append(f"{at(phase + fade)} {{ opacity: {level:g}; }}")
                    elif level < before:
                        stops.append(f"{at(phase + fade / 2)} {{ opacity: {level:g}; }}")
                    stops.append(f"{at(phase + 1)} {{ opacity: {level:g}; }}")
                out.append(f"  @keyframes {name} {{ {' '.join(stops)} }}")
                out.append(f"  .{name} {{ animation: {name} {total:g}s linear infinite; }}")
            out.append("  @media (prefers-reduced-motion: reduce) { * { animation: none !important; } }")
        return "\n".join(out) + "\n"

    def svg(self, still: int | None = None) -> str:
        return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" role="img" aria-label="{self.label}">',
                          f"<style>{self.rules(still)}</style>",
                          f'<rect width="{self.width}" height="{self.height}" rx="8" fill="{PANEL}"/>',
                          *self.body, "</svg>"]) + "\n"


# ---- drawing ----

def uri(image: np.ndarray) -> str:
    """An (H, W, 3) or (H, W) uint8 picture as a data: address, so it can sit inside the SVG."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def tile(x: float, y: float, size: float, image: np.ndarray, made: bool = False, css: str = "") -> str:
    """A small picture with a thin edge: grey for a real frame, orange for one a model made."""
    return (f'<g class="{css}"><image href="{uri(image)}" x="{x}" y="{y}" width="{size}" height="{size}" preserveAspectRatio="none"/>'
            f'<rect x="{x}" y="{y}" width="{size}" height="{size}" class="edge{" made" if made else ""}"/></g>')


def box(x: float, y: float, w: float, h: float, label: str, hot: str = "") -> str:
    """A named part. `hot` is the class that lights its outline."""
    glow = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="hot {hot}"/>' if hot else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="box"/>{glow}'
            f'<text x="{x + w / 2}" y="{y + h / 2 + 4.5}" class="mid">{label}</text>')


def arrow(points: str, tip: tuple[float, float], heading: str, hot: str = "") -> str:
    """A line along the path `points`, with a head at `tip` pointing `heading` (right, left, up or down)."""
    x, y = tip
    head = {"right": f"{x},{y} {x - 7},{y - 4} {x - 7},{y + 4}", "left": f"{x},{y} {x + 7},{y - 4} {x + 7},{y + 4}",
            "down": f"{x},{y} {x - 4},{y - 7} {x + 4},{y - 7}", "up": f"{x},{y} {x - 4},{y + 7} {x + 4},{y + 7}"}[heading]
    out = f'<path d="{points}" class="wire"/><polygon points="{head}" class="tip"/>'
    if hot:
        out += f'<g class="{hot}"><path d="{points}" class="wire on"/><polygon points="{head}" class="tip on"/></g>'
    return out


def mosaic(latent: np.ndarray) -> np.ndarray:
    """A (4, 16, 16) latent as one grey picture: its channels side by side in a 2 x 2 block, each from its own lowest value to its highest."""
    cells = []
    for channel in latent:
        low, high = float(channel.min()), float(channel.max())
        cells.append(np.zeros(channel.shape, dtype=np.uint8) if high == low else np.round((channel - low) / (high - low) * 255).astype(np.uint8))
    block = np.block([[cells[0], cells[1]], [cells[2], cells[3]]])
    return np.repeat(block[..., None], 3, axis=2)


def shares(ball_pixels: int, weight: int, pixels: int = 64 * 64) -> tuple[float, float]:
    """The ball's share of the loss before and after its error is multiplied by `weight`, if every pixel were equally wrong."""
    return ball_pixels / pixels, ball_pixels * weight / (pixels - ball_pixels + ball_pixels * weight)


# ---- the diagrams ----

def versions(tiles: dict) -> Anim:
    """The two versions, each as a loop. Phase 0 sets up; phases 1 to 4 and 5 to 8 are two turns of the loop.

    A phase lasts 4 seconds: each has two captions to read, one per version, about 20 words between them.
    """
    a = Anim(396, 9, 4.0, "The pixel version and the latent version as loops. In the latent version the encoder is used once, on the "
             "start frames; the model's own latents are fed back; and the decoder only draws the picture.", poster=3)
    start = a.at(0, low=0.3)
    runs, makes, shows, joins = a.at({1, 5}), a.at({2, 6}), a.at({3, 7}), a.at({4, 8})
    turns = (a.at({0, 1, 2, 3}), a.at({4, 5, 6, 7}), a.at(8))  # which history is on show

    for latent, y in ((False, 8), (True, 206)):
        what = "latent" if latent else "frame"
        history = tiles["latents"] if latent else tiles["frames"]  # 4 real, then the model's own
        a.add(f'<text x="24" y="{y + 20}" class="head">{"LATENT" if latent else "PIXEL"} VERSION</text>')

        # The 4 real start frames, and how they get into the history.
        a.add(f'<g class="{start}"><text x="24" y="{y + 48}" class="soft small">4 real start frames</text>')
        a.add(*[tile(24 + 33 * j, y + 56, 30, tiles["frames"][j]) for j in range(4)])
        if latent:
            a.add(arrow(f"M157 {y + 71}H168", (169, y + 71), "right"), box(170, y + 51, 62, 40, "encoder"),
                  arrow(f"M233 {y + 71}H244", (245, y + 71), "right"),
                  f'<text x="201" y="{y + 108}" class="soft small mid">used once</text></g>')
        else:
            a.add(arrow(f"M157 {y + 71}H244", (245, y + 71), "right"), f'<text x="200" y="{y + 63}" class="soft small mid">as they are</text></g>')

        # The last 4, and the buttons pressed with them.
        a.add(f'<text x="250" y="{y + 42}" class="soft small">last 4 {what}s</text>')
        for turn, shown in enumerate(turns):
            a.add(f'<g class="{shown}">')
            for j in range(4):
                a.add(tile(250 + 44 * j, y + 51, 40, history[j + turn], made=j + turn >= 4))
                a.add(f'<rect x="{250 + 44 * j}" y="{y + 97}" width="40" height="16" rx="3" class="box"/>'
                      f'<text x="{270 + 44 * j}" y="{y + 109}" class="small mid soft">{BUTTONS[tiles["buttons"][j + turn]]}</text>')
            a.add("</g>")
        a.add(f'<text x="250" y="{y + 128}" class="soft small">and the last 4 buttons</text>')

        a.add(arrow(f"M427 {y + 71}H445", (446, y + 71), "right", runs), box(448, y + 45, 118, 52, "diffusion model", runs),
              arrow(f"M567 {y + 71}H585", (586, y + 71), "right", makes))
        a.add(f'<text x="608" y="{y + 107}" class="soft small mid">next {what}</text>', f'<rect x="588" y="{y + 51}" width="40" height="40" class="empty"/>')
        a.add(tile(588, y + 51, 40, history[4], made=True, css=a.at({2, 3})), tile(588, y + 51, 40, history[5], made=True, css=a.at({6, 7})))

        # Back into the history.
        a.add(arrow(f"M608 {y + 49}V{y + 30}H402V{y + 48}", (402, y + 49), "down", joins),
              f'<text x="505" y="{y + 24}" class="small mid accent {joins}">joins the last 4; the oldest drops out</text>')

        if latent:
            a.add(arrow(f"M629 {y + 71}H647", (648, y + 71), "right", shows), box(650, y + 51, 62, 40, "decoder", shows),
                  arrow(f"M713 {y + 71}H729", (730, y + 71), "right", shows))
            a.add(f'<text x="732" y="{y + 34}" class="soft small">on screen</text>', f'<rect x="732" y="{y + 43}" width="56" height="56" class="empty"/>')
            a.add(tile(732, y + 43, 56, tiles["decoded"][0], made=True, css=a.at({3, 4, 5, 6})), tile(732, y + 43, 56, tiles["decoded"][1], made=True, css=a.at({7, 8})))
            a.says(24, y + 160, {0: "The encoder turns the 4 start frames into latents. It is not used again.",
                                 (1, 5): "The model reads the last 4 latents and the buttons",
                                 (2, 6): "and generates the next latent.",
                                 (3, 7): "The decoder draws it for the screen. Nothing comes back from the decoder.",
                                 (4, 8): "The latent itself joins the last 4."})
        else:
            a.add(f'<text x="642" y="{y + 75}" class="soft small {shows}">this is the picture on screen</text>')
            a.says(24, y + 160, {0: "It starts from 4 real frames.",
                                 (1, 5): "The model reads the last 4 frames and the buttons",
                                 (2, 6): "and generates the next frame.",
                                 (3, 7): "That frame is what you see.",
                                 (4, 8): "It joins the last 4, and the oldest drops out."})
    a.add('<line x1="24" y1="192" x2="784" y2="192" class="rule"/>')
    return a


def layers() -> Anim:
    """The autoencoder as blocks, each the picture after one layer, before and after the two added layers."""
    a = Anim(276, 2, 3.4, "The autoencoder's layers. The encoder goes from the 64 by 64 frame down to the 16 by 16 latent with 4 channels, "
             "and the decoder back up. One layer was added on each side: one that squeezes 128 channels to 4, and one at full size before the picture.", poster=1)
    before, after = a.at(0), a.at(1)
    x0 = 24  # the blocks below are placed for a picture 760 wide; this centres them in 808
    blocks = ((74, 46, 10, 128, "64×64", "×3", ""), (120, 46, 44, 128, "64×64", "×128", ""), (198, 78, 44, 64, "32×32", "×128", ""),
              (276, 94, 44, 32, "16×16", "×128", "new"), (354, 94, 12, 32, "16×16", "×4", "latent"), (400, 94, 44, 32, "16×16", "×128", ""),
              (478, 78, 44, 64, "32×32", "×128", ""), (556, 46, 44, 128, "64×64", "×128", "new"), (634, 46, 10, 128, "64×64", "×3", ""))
    for x, top, w, h, grid, channels, kind in blocks:
        x += x0
        fill = f'fill="{INK}" stroke="{INK}"' if kind == "latent" else 'class="box"'
        seen = after if kind == "new" else ""
        a.add(f'<g class="{seen}"><rect x="{x}" y="{top}" width="{w}" height="{h}" {fill}/>')
        if kind == "new":
            a.add(f'<rect x="{x}" y="{top}" width="{w}" height="{h}" class="hot"/><text x="{x + w / 2}" y="{top - 10}" class="small mid accent">added</text>')
        a.add(f'<text x="{x + w / 2}" y="{top + h + 20}" class="small mid">{grid}</text><text x="{x + w / 2}" y="{top + h + 35}" class="small mid">{channels}</text></g>')
    for x in (88, 166, 368, 446):  # the links that are the same before and after
        a.add(f'<path d="M{x + x0} 110h28" class="wire"/>')
    a.add(f'<g class="{after}"><path d="M{244 + x0} 110h28M{322 + x0} 110h28M{524 + x0} 110h28M{602 + x0} 110h28" class="wire"/></g>',
          f'<g class="{before}"><path d="M{244 + x0} 110H{352 + x0}M{524 + x0} 110H{632 + x0}" class="wire"/></g>')
    a.add(f'<text x="{79 + x0}" y="30" class="small mid">frame</text><text x="{360 + x0}" y="80" class="small mid head">latent</text><text x="{639 + x0}" y="30" class="small mid">rebuilt</text>',
          f'<text x="{215 + x0}" y="226" class="soft small mid">encoder</text><text x="{505 + x0}" y="226" class="soft small mid">decoder</text>')
    a.says(24, 256, {0: "Before: one encoder layer both halves the grid and squeezes 128 channels to 4.",
                     1: "After: one layer halves and a new one squeezes. The decoder gets a new full-size layer before the picture."})
    return a


def weight(tiles: dict, ball_weight: int = 20) -> Anim:
    """A close-up of the ball, the weight each of its pixels' error is given, and the ball's share of the loss."""
    crop, mask = tiles["ball_crop"], tiles["ball_crop_mask"]
    a = Anim(262, 2, 3.4, f"What counting ball pixels {ball_weight} times does. With plain squared error every pixel counts once and the ball is a "
             f"thousandth of the loss. With the ball's error multiplied by {ball_weight} it is about {ball_weight} times that.", poster=1)
    plain, weighted = a.at(0), a.at(1)
    cells, cell = crop.shape[0], 14
    side = cells * cell
    a.add(f'<text x="24" y="34" class="soft small">a real frame, {cells} pixels across</text>', tile(24, 44, side, crop))
    a.add('<text x="236" y="34" class="soft small">how much each pixel\'s error counts</text>')
    for r in range(cells):
        for c in range(cells):
            x, y = 236 + c * cell, 44 + r * cell
            a.add(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" class="box"/>')
            if mask[r, c]:
                a.add(f'<g class="{weighted}"><rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{ACCENT}"/>'
                      f'<text x="{x + cell / 2}" y="{y + cell - 3.5}" class="mid" style="font-size: 9px; fill: {PAGE}; font-weight: 700">{ball_weight}</text></g>')
    ball = int(tiles["ball_pixels"])
    before, after = shares(ball, ball_weight)
    a.add(f'<text x="236" y="{44 + side + 18}" class="soft small {plain}">every pixel counts once</text>',
          f'<text x="236" y="{44 + side + 18}" class="small accent {weighted}">the {ball} ball pixels count {ball_weight} times</text>')
    a.add('<text x="452" y="34" class="soft small">the ball\'s share of the loss</text>',
          f'<text x="452" y="96" class="big {plain}">{before * 100:.1f}%</text><text x="452" y="96" class="big accent {weighted}">{after * 100:.1f}%</text>',
          f'<text x="452" y="124" class="soft {plain}">{ball} pixels out of {64 * 64:,}</text>',
          f'<text x="452" y="124" class="soft {weighted}">{ball} × {ball_weight} = {ball * ball_weight} out of {64 * 64 - ball + ball * ball_weight:,}</text>',
          '<text x="452" y="150" class="soft small">if every pixel were equally wrong</text>')
    a.says(452, 196, {0: "Erasing the ball costs almost nothing.", 1: "Erasing the ball is no longer free."})
    return a


def collect_tiles(data: str, pixel: str, latent: str, device: str, seed: int = 0, made: int = 6) -> dict:
    """Run both models on one held-back clip and gather every small picture the diagrams show."""
    import torch

    from wm import world
    from wm.checks.ball_survival import recorded_centres
    from wm.dataset import CONTEXT, WindowDataset
    from page.figures import as_images, clips_with_a_ball, crop_round
    from wm.train_autoencoder import ball_mask

    frames, actions, _, _ = clips_with_a_ball(data, made, 1, seed)
    real = as_images(frames)[0]  # (4 + made, 64, 64, 3)
    tiles = {"buttons": [int(b) for b in actions[0]]}

    with torch.no_grad():
        model, _ = world.load_world_model(pixel, device)
        torch.manual_seed(seed)
        drawn = as_images(model.rollout(frames[:, :CONTEXT].to(device), actions.to(device)))[0]
        tiles["frames"] = list(real[:CONTEXT]) + list(drawn)

        model, _ = world.load_world_model(latent, device)
        torch.manual_seed(seed)
        window = model.start(frames[:, :CONTEXT].to(device))
        latents, decoded = [w for w in window[0].float().cpu().numpy()], []
        for step in range(2):
            frame, window = model.step(window, actions[:, step : step + CONTEXT].to(device))
            latents.append(window[0, -1].float().cpu().numpy())
            decoded.append(as_images(frame)[0])
        tiles["latents"], tiles["decoded"] = [mosaic(one) for one in latents], decoded

    # A close-up of the ball in a real frame, with the pixels the autoencoder's loss counts as the ball.
    ball_xy = np.load(Path(data) / "ball_xy.npy")
    in_field = np.nonzero((ball_xy[:, 1] > 110) & (ball_xy[:, 1] < 170) & (ball_xy[:, 0] > 40) & (ball_xy[:, 0] < 120))[0]
    usual = [int(i) for i in in_field[len(in_field) // 2 :] if ball_mask(ball_xy[i : i + 1]).sum() == 4]  # the mask covers 2 to 6 pixels
    index = usual[0]
    frame = np.array(WindowDataset(data, context=CONTEXT, in_memory=False).frames[index])
    mask = ball_mask(ball_xy[index : index + 1])[0]
    centre, _ = recorded_centres(ball_xy[index : index + 1])
    tiles["ball_crop"] = crop_round(frame, centre[0], 6)
    tiles["ball_crop_mask"] = crop_round(mask, centre[0], 6) > 0
    tiles["ball_pixels"] = int(mask.sum())
    return tiles


DIAGRAMS = {"versions": versions, "layers": lambda tiles: layers(), "weight": weight}


def main() -> None:
    import torch

    from page.figures import HELDOUT, LATENT, PIXEL

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("diagram", nargs="?", default="all", choices=("all", *DIAGRAMS))
    parser.add_argument("--data", default=HELDOUT)
    parser.add_argument("--pixel", default=PIXEL)
    parser.add_argument("--latent", default=LATENT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0, help="picks the clip")
    parser.add_argument("--stills", default=None, help="also write every phase of each diagram as a still SVG into this folder, for checking")
    args = parser.parse_args()

    from wm.autoencoder import BALL_WEIGHT

    tiles = collect_tiles(args.data, args.pixel, args.latent, args.device, args.seed)
    for name in DIAGRAMS if args.diagram == "all" else (args.diagram,):
        diagram = weight(tiles, BALL_WEIGHT) if name == "weight" else DIAGRAMS[name](tiles)
        path = OUT / f"diagram_{name}.svg"
        path.write_text(diagram.svg())
        print(f"  saved {path}  ({diagram.width}x{diagram.height}, {diagram.phases} phases of {diagram.seconds:g} s, {path.stat().st_size / 1024:.0f} kB)")
        if args.stills:
            Path(args.stills).mkdir(parents=True, exist_ok=True)
            for phase in range(diagram.phases):
                (Path(args.stills) / f"{name}_{phase}.svg").write_text(diagram.svg(still=phase))


if __name__ == "__main__":
    main()
