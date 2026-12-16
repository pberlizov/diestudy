"""Command line: the shipped link models by name, plain errors, quiet figures."""
import os

import pytest

from diestudy import cli


def test_shipped_models_by_name_turn_on_the_networks():
    for name in ("greek", "archive"):
        path, net = cli._model(name, False)
        assert os.path.exists(path) and net
    assert cli._model("my_model.json", False) == ("my_model.json", False)
    assert cli._model(None, True) == (None, True)


def test_a_missing_file_gives_one_plain_sentence(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(tmp_path / "nothing.csv"), str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert e.value.code == 1 and err == "diestudy: Cannot find %s.\n" % (tmp_path / "nothing.csv")


def test_figures_fall_back_quietly_without_plex(caplog, monkeypatch):
    """The report's figures ask for IBM Plex Sans and fall back to DejaVu Sans without a findfont warning. Control: the
    0.4.0 draft named Plex as a family, which warned on every machine without it."""
    from matplotlib import font_manager
    from diestudy import plots, style
    if "IBM Plex Sans" in {f.name for f in font_manager.fontManager.ttflist}:
        pytest.skip("IBM Plex Sans is installed here")
    font_manager.FontManager._findfont_cached.cache_clear()
    plots.accumulation(["a", "a", "b", "c", "c", "d"], 6.0, "Dies seen")
    assert "findfont" not in caplog.text
    draft = dict(style.matplotlib_style(), **{"font.family": ["IBM Plex Sans", "DejaVu Sans", "sans-serif"]})
    monkeypatch.setattr(style, "matplotlib_style", lambda: draft)
    font_manager.FontManager._findfont_cached.cache_clear()
    plots.accumulation(["a", "a", "b", "c", "c", "d"], 6.0, "Dies seen")
    assert "findfont" in caplog.text


def test_options_are_checked_with_a_plain_reason():
    import argparse
    assert cli._output_range("10000,30000") == (10000, 30000) and cli._output_range("5000") == (5000, 5000)
    for bad in ("10,000,30,000", "30000,10000", "many", "0,10"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._output_range(bad)
    assert cli._probability("0.5") == 0.5
    for bad in ("1.5", "0", "high"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._probability(bad)


def test_a_folder_without_photographs_or_study_gives_one_plain_sentence(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "notes.txt").write_text("no coins here")
    with pytest.raises(SystemExit) as e:
        cli.main(["study", str(tmp_path / "empty"), "--no-review"])
    assert e.value.code == 1 and "No photographs in" in capsys.readouterr().err
    assert not (tmp_path / "empty_study").exists()  # nothing left behind
    with pytest.raises(SystemExit) as e:
        cli.main(["review", str(tmp_path / "empty"), "--no-browser"])
    assert e.value.code == 1 and "is not a study folder" in capsys.readouterr().err


def test_the_summary_names_the_images_left_out(capsys):
    cli._summary("out", {"images": 1400, "pairs_scored": 36000, "prep_errors": {"a/c7_obv.jpg": "ValueError: x"}})
    text = capsys.readouterr().out
    assert "1,400 images, 36,000 pairs compared." in text and "Left out 1 image that could not be read:" in text
    assert "  a/c7_obv.jpg" in text
    cli._summary("out", {"images": 2, "pairs_scored": 1, "prep_errors": {}})
    assert "Left out" not in capsys.readouterr().out
