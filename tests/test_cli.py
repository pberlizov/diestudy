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
