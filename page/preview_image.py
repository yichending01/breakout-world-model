"""The picture link previews show (LinkedIn, Slack, X), from the og:image tag in docs/index.html.

    python -m page.preview_image

Takes one frame of the latent model being played (docs/media/play_latent.gif), enlarges it 8 times
and centres it on a 1200x627 canvas in the page's background colour. 1200x627 is the size LinkedIn
asks for. Sites crop previews to different shapes (a wide box for posts, a squarer one on the
profile's project card), so the frame sits in the middle with room on every side and survives
either crop.
"""

from pathlib import Path

from PIL import Image

from page.figures import PAGE

SOURCE = Path("docs/media/play_latent.gif")
OUT = Path("docs/media/preview.png")
SIZE = (1200, 627)
FRAME = 252  # a frame with the ball in mid-flight and the paddle on screen
SCALE = 8  # 64 px -> 512 px


def main() -> None:
    gif = Image.open(SOURCE)
    gif.seek(FRAME)
    frame = gif.convert("RGB")
    # The GIF is the 64x64 frame enlarged 3 times; take it back to 64x64 so it is enlarged by a whole number.
    frame = frame.resize((64, 64), Image.NEAREST).resize((64 * SCALE, 64 * SCALE), Image.NEAREST)
    canvas = Image.new("RGB", SIZE, PAGE)
    canvas.paste(frame, ((SIZE[0] - frame.width) // 2, (SIZE[1] - frame.height) // 2))
    canvas.save(OUT, optimize=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
