"""The animated diagrams: which phase shows what, that a still is still, and that each one is a whole SVG.

The diagrams are checked by eye for layout; these are the parts that can be wrong without it showing.
"""

import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from page.diagrams import DIAGRAMS, WIDTH, Anim, mosaic, shares, weight


def fake_tiles() -> dict:
    """Pictures of the right shapes, as collect_tiles returns them, without running a model."""
    rng = np.random.default_rng(0)
    picture = lambda size=64: rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    mask = np.zeros((12, 12), dtype=bool)
    mask[5:7, 5:7] = True
    return {"buttons": [0, 1, 2, 3, 0, 2, 3, 0, 1], "frames": [picture() for _ in range(10)],
            "latents": [picture(32) for _ in range(6)], "decoded": [picture(), picture()],
            "ball_crop": picture(12), "ball_crop_mask": mask, "ball_pixels": 4}


def keyframes(rules: str, name: str) -> dict[float, float]:
    """The stops of one @keyframes rule: percent to opacity."""
    body = re.search(rf"@keyframes {name} {{ (.*) }}\n", rules).group(1)
    return {float(percent): float(level) for percent, level in re.findall(r"([\d.]+)% { opacity: ([\d.]+); }", body)}


# ---- phases ----


def test_the_same_phases_share_a_class_and_different_ones_do_not():
    a = Anim(100, phases=4, seconds=1.0, label="x")
    assert a.at(1) == a.at({1}) == a.at((1,))
    assert a.at(1) != a.at((1, 2)) and a.at(1) != a.at(1, low=0.3)


def test_a_phase_the_diagram_does_not_have_is_refused():
    with pytest.raises(ValueError, match="0..3"):
        Anim(100, phases=4, seconds=1.0, label="x").at(4)


def test_each_phase_ends_at_its_own_level_and_the_loop_closes():
    a = Anim(100, phases=4, seconds=2.0, label="x")
    name = a.at((1, 2), low=0.25)
    stops = keyframes(a.rules(), name)
    assert [stops[percent] for percent in (25.0, 50.0, 75.0, 100.0)] == [0.25, 1.0, 1.0, 0.25]
    assert stops[0.0] == stops[100.0]
    assert f".{name} {{ animation: {name} 8s linear infinite; }}" in a.rules()


def test_what_leaves_is_gone_before_what_arrives_starts_to_show():
    a = Anim(100, phases=2, seconds=1.0, label="x")
    first, second = a.at(0), a.at(1)
    leaving, arriving = keyframes(a.rules(), first), keyframes(a.rules(), second)
    # Phase 1 starts at 50%. Its change takes a fifth of the phase: 50% to 60%, with the handover at 55%.
    assert leaving[55.0] == 0.0
    assert arriving[55.0] == 0.0 and arriving[60.0] == 1.0


def test_a_still_does_not_move_and_shows_the_phase_asked_for():
    a = Anim(100, phases=3, seconds=1.0, label="x", poster=2)
    name = a.at(1)
    assert "@keyframes" not in a.rules(still=1) and f".{name} {{ opacity: 1; }}" in a.rules(still=1)
    # Before the animation starts, and for a reader who asked for less motion, the poster phase shows.
    assert f".{name} {{ opacity: 0; }}" in a.rules() and "prefers-reduced-motion" in a.rules()


def test_changing_text_is_written_once_for_each_set_of_phases():
    a = Anim(100, phases=3, seconds=1.0, label="x")
    a.says(10, 20, {0: "first", (1, 2): "then"})
    assert len(a.body) == 2 and ">first</text>" in a.body[0] and a.at((1, 2)) in a.body[1]


# ---- the numbers and pictures inside ----


def test_a_latent_becomes_its_four_channels_in_a_block_each_on_its_own_scale():
    latent = np.zeros((4, 16, 16), dtype=np.float32)
    latent[0, 0, 0], latent[1, 0, 0], latent[3] = 5.0, -100.0, 7.0  # channel 3 is flat
    picture = mosaic(latent)
    assert picture.shape == (32, 32, 3) and picture.dtype == np.uint8
    assert picture[0, 0, 0] == 255 and picture[0, 1, 0] == 0  # channel 0: its one high value is white
    assert picture[0, 16, 0] == 0 and picture[0, 17, 0] == 255  # channel 1: its one low value is black
    assert (picture[16:, 16:] == 0).all()  # a flat channel has no scale, and is drawn black


def test_the_balls_share_of_the_loss_before_and_after_weighting():
    before, after = shares(4, 20)
    assert before == pytest.approx(4 / 4096) and after == pytest.approx(80 / 4172)
    assert shares(4, 1)[0] == pytest.approx(shares(4, 1)[1])


def test_the_weight_diagram_prints_the_shares_it_computes():
    drawn = weight(fake_tiles(), ball_weight=20).svg()
    assert "1.9%" in drawn and "0.1%" in drawn and "4 × 20 = 80 out of 4,172" in drawn


# ---- whole diagrams ----


@pytest.mark.parametrize("name", list(DIAGRAMS))
def test_every_diagram_is_a_whole_svg_at_the_pages_width(name):
    diagram = DIAGRAMS[name](fake_tiles())
    root = ET.fromstring(diagram.svg())
    assert root.attrib["viewBox"] == f"0 0 {WIDTH} {diagram.height}" and root.attrib["aria-label"]
    assert 0 <= diagram.poster < diagram.phases
    # Every class an element uses has its rule, in the moving version and in each still.
    used = set(re.findall(r"\bp\d+\b", " ".join(diagram.body)))
    assert used <= set(diagram.classes.values())
    for phase in range(diagram.phases):
        ET.fromstring(diagram.svg(still=phase))
