"""The per-step chart must draw every series, write the same numbers as a table, and refuse runs that do not match."""

import csv
import json
import sys

import pytest

from page import ball_by_step_chart
from page.ball_by_step_chart import load, spread_labels, svg, write_csv


def results(on_track: list[float], clips: int = 8, seed: int = 0) -> dict:
    """What `wm.checks.ball_survival --every-step` saves, for a rollout as long as `on_track`."""
    steps = list(range(1, len(on_track) + 1))
    return {"step": 500000, "clips": clips, "seed": seed, "data": "data/breakout_heldout",
            "every_step": {"step": steps, "clips_counted": [clips] * len(steps), "real_game_ball_found": [0.95] * len(steps),
                           "on_track": on_track, "elsewhere": [(1 - v) / 2 for v in on_track], "stray": [0.0] * len(steps),
                           "no_ball": [(1 - v) / 2 for v in on_track]}}


def saved(folder, name: str, data: dict) -> str:
    path = folder / name
    path.write_text(json.dumps(data))
    return str(path)


# ---- spread_labels ----


def test_labels_that_are_far_apart_stay_where_they_are():
    assert spread_labels([100.0, 160.0], 15) == [100.0, 160.0]


def test_labels_that_would_overlap_are_moved_apart_about_their_middle_and_keep_their_order():
    placed = spread_labels([104.0, 100.0], 15)
    assert placed[0] - placed[1] == pytest.approx(15)
    assert sum(placed) / 2 == pytest.approx(102)


# ---- load ----


def test_a_file_without_every_step_results_is_refused(tmp_path):
    path = saved(tmp_path, "plain.json", {"step": 500000, "clips": 8})
    with pytest.raises(SystemExit, match="--every-step"):
        load(path)


# ---- svg and write_csv ----


def with_real_states(data: dict) -> dict:
    """The same results with the real game's other two states, as wm.checks.ball_survival now saves them."""
    steps = len(data["every_step"]["step"])
    data["every_step"].update({"real_game_elsewhere": [0.0] * steps, "real_game_stray": [0.0] * steps, "real_game_no_ball": [0.05] * steps})
    return data


def test_the_chart_has_a_line_for_each_model_and_for_the_real_game_in_each_panel():
    runs = {"pixel": with_real_states(results([0.9, 0.8, 0.7] * 10)), "latent": with_real_states(results([0.9, 0.7, 0.5] * 10))}
    chart = svg(runs, "8 rollouts")
    assert chart.count('<path d="M') == 9  # three panels of three lines
    assert chart.count('class="line real"') == 4  # one in each panel and its legend entry
    assert "70%" in chart and "50%" in chart  # the last values, written at the ends of the lines
    assert ">95%<" in chart and ">5%<" in chart and ">0%<" in chart  # and the real game's: on the path, no ball, elsewhere
    assert "8 rollouts" in chart


def test_a_result_file_without_the_real_games_other_states_has_its_line_in_the_first_panel_only():
    runs = {"pixel": results([0.9, 0.8, 0.7] * 10), "latent": results([0.9, 0.7, 0.5] * 10)}
    chart = svg(runs, "8 rollouts")
    assert chart.count('<path d="M') == 7
    assert chart.count('class="line real"') == 2  # its line and its legend entry


def test_each_axis_has_its_own_title_and_the_legend_names_the_real_game_plainly():
    runs = {"pixel": results([0.9, 0.8, 0.7] * 10), "latent": results([0.9, 0.7, 0.5] * 10)}
    chart = svg(runs, "8 rollouts")
    assert f'text-anchor="middle">{ball_by_step_chart.X_TITLE}</text>' in chart
    assert f'rotate(-90)" text-anchor="middle">{ball_by_step_chart.Y_TITLE}</text>' in chart  # up the left side
    assert ">Real game</text>" in chart and "same detector" not in chart


def test_the_chart_follows_the_reader_unless_a_theme_is_fixed():
    runs = {"pixel": results([0.9, 0.8, 0.7] * 10), "latent": results([0.9, 0.7, 0.5] * 10)}
    auto, dark, light = (svg(runs, "8 rollouts", theme) for theme in ("auto", "dark", "light"))
    assert "prefers-color-scheme" in auto and "#ffffff" in auto and "#191919" in auto
    assert "prefers-color-scheme" not in dark and "--surface: #191919" in dark and "#ffffff" not in dark
    assert "prefers-color-scheme" not in light and "--surface: #ffffff" in light
    assert svg(runs, "8 rollouts") == auto
    with pytest.raises(ValueError):
        svg(runs, "8 rollouts", "sepia")


def test_the_table_has_one_row_a_step_and_the_gap_in_points(tmp_path):
    runs = {"pixel": results([0.9, 0.8]), "latent": results([0.85, 0.6])}
    write_csv(tmp_path / "table.csv", runs)
    rows = list(csv.DictReader((tmp_path / "table.csv").open()))
    assert [row["step"] for row in rows] == ["1", "2"]
    assert float(rows[1]["pixel_on_track"]) == 0.8 and float(rows[1]["latent_on_track"]) == 0.6
    assert [float(row["on_track_gap_points"]) for row in rows] == [5.0, 20.0]
    assert float(rows[0]["seconds"]) == pytest.approx(1 / 15, abs=1e-3)
    assert float(rows[0]["real_game_ball_found"]) == 0.95 and "real_game_no_ball" not in rows[0]


def test_the_table_has_the_real_games_other_states_when_the_results_do(tmp_path):
    runs = {"pixel": with_real_states(results([0.9, 0.8])), "latent": with_real_states(results([0.85, 0.6]))}
    write_csv(tmp_path / "table.csv", runs)
    rows = list(csv.DictReader((tmp_path / "table.csv").open()))
    assert float(rows[0]["real_game_no_ball"]) == 0.05 and float(rows[0]["real_game_elsewhere"]) == 0.0


# ---- main ----


def test_main_writes_the_chart_and_the_table(tmp_path, monkeypatch, capsys):
    pixel = saved(tmp_path, "pixel.json", results([0.9, 0.8, 0.7] * 5))
    latent = saved(tmp_path, "latent.json", results([0.9, 0.7, 0.5] * 5))
    out = tmp_path / "charts" / "ball.svg"
    monkeypatch.setattr(sys, "argv", ["ball_by_step_chart", "--pixel", pixel, "--latent", latent, "--out", str(out)])
    ball_by_step_chart.main()
    assert out.read_text().startswith("<svg") and out.with_suffix(".csv").exists()
    printed = capsys.readouterr().out
    assert "8 rollouts of 1 second each" in printed and "step 15" in printed
    assert "8 rollouts of 1 second each" in out.read_text()


def test_main_refuses_two_runs_on_different_clips(tmp_path, monkeypatch):
    pixel = saved(tmp_path, "pixel.json", results([0.9, 0.8], seed=0))
    latent = saved(tmp_path, "latent.json", results([0.9, 0.7], seed=1))
    monkeypatch.setattr(sys, "argv", ["ball_by_step_chart", "--pixel", pixel, "--latent", latent, "--out", str(tmp_path / "ball.svg")])
    with pytest.raises(SystemExit, match="differ in seed"):
        ball_by_step_chart.main()
