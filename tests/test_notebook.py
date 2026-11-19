import ast
from pathlib import Path

import matplotlib
import nbformat

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_schema_syntax_and_clean_outputs():
    nb = nbformat.read(ROOT / "notebooks/01_eda.ipynb", as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.outputs == []
            assert cell.execution_count is None


def test_notebook_missing_data_is_executable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("S6E11_DATA_DIR", str(tmp_path / "missing_csvs"))
    nb = nbformat.read(ROOT / "notebooks/01_eda.ipynb", as_version=4)
    scope = {"__name__": "__main__"}
    for cell in nb.cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "01_eda.ipynb", "exec"), scope)
    assert scope["AVAILABLE"] is False
    assert "train.csv" in capsys.readouterr().out
    assert len(scope["missing_files"]) == 3
    assert not (tmp_path / "missing_csvs").exists()
