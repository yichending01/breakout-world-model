"""The page's serve chart must read what the checks saved, leave out what does not belong, and draw every series."""

import csv
import json

from page.charts import polyline, read_loss, read_serve, serve_svg


def serve_file(folder, step: int, served: float, suffix: str = "") -> None:
    (folder / f"serve_test_{step:07d}{suffix}.json").write_text(json.dumps({"step": step, "served": served, "windows": 512}))


def test_a_path_goes_through_its_points_in_order():
    assert polyline([(1, 2), (3.5, 4), (5, 6.04)]) == "M1.0,2.0 L3.5,4.0 L5.0,6.0"


def test_serve_results_come_back_in_order_without_those_for_another_feedback(tmp_path):
    serve_file(tmp_path, 20000, 0.5)
    serve_file(tmp_path, 10000, 0.25)
    serve_file(tmp_path, 20000, 0.9, suffix="_straight")
    assert read_serve(tmp_path) == [(10000, 0.25), (20000, 0.5)]


def test_the_loss_is_the_median_of_each_stretch_of_updates(tmp_path):
    with open(tmp_path / "log.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "loss"])
        for step, loss in ((100, 3.0), (200, 1.0), (300, 2.0), (1100, 9.0), (1200, 7.0), (1300, 8.0)):
            writer.writerow([step, loss])
    assert read_loss(tmp_path, every=1000) == [(1000, 2.0), (2000, 8.0)]


def test_the_serve_chart_has_a_dot_for_every_checkpoint_and_names_the_ones_asked_for():
    raw, averaged = [(10_000, 0.2), (20_000, 0.9), (30_000, 0.15)], [(40_000, 0.99), (50_000, 0.98)]
    loss = [(step, 0.01 / step * 10_000) for step in range(10_000, 50_001, 10_000)]
    chart = serve_svg(raw, averaged, loss, trials=512, labels=((30_000, "end", -8, 14),))
    assert chart.count('class="dot raw"') == 3 and chart.count('class="dot averaged"') == 2
    assert "15% at 30,000" in chart and "at 20,000" not in chart
    assert "averaging switched on" in chart
    assert "512 trials" in chart


def test_a_run_with_no_averaged_checkpoints_draws_no_switch_line():
    chart = serve_svg([(10_000, 0.2), (20_000, 0.9)], [], [(10_000, 0.01), (20_000, 0.001)], trials=512, labels=())
    assert "averaging switched on" not in chart
