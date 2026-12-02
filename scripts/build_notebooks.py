"""Build (and optionally execute) the thin notebooks. Usage: python scripts/build_notebooks.py"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def md(s: str):
    return nbf.v4.new_markdown_cell(s)


def code(s: str):
    return nbf.v4.new_code_cell(s)


def eda() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 01 · EDA & labels (C-MAPSS FD001)\nThin notebook — all logic lives in `src/pm`. Figures are saved to `reports/figures/`."),
        code("from IPython.display import Image, display\nfrom pm import config, data, labels, eda\ntrain = data.load_train()\nprint(train.shape, train['unit'].nunique(), 'units')\ntrain.head()"),
        md("## Near-constant sensors\nA sensor is dropped when it has ≤2 distinct values or std < `config.MIN_STD` on the train set. Operating settings are dropped too (single operating regime in FD001)."),
        code("stats = data.sensor_statistics(train)\ndisplay(stats)\nprint('kept   :', data.select_sensors(train))\nprint('dropped:', [c for c in config.SENSOR_COLS if c not in data.select_sensors(train)])"),
        code("for p in eda.run_all():\n    display(Image(str(p)))"),
        md("## Labels\n`rul_raw = max_cycle(unit) - cycle`; `rul = min(rul_raw, RUL_CLIP)`; `fails_within_H = rul_raw <= H` (both configurable in `config.py`)."),
        code("lab = labels.add_alert_label(labels.add_rul(train))\nprint('RUL_CLIP =', config.RUL_CLIP, '| horizon =', config.ALERT_HORIZON)\nprint('positive rate:', lab[config.alert_label_name()].mean().round(3))\nlab[['unit','cycle','rul_raw','rul',config.alert_label_name()]].tail()"),
    ]
    return nb


def modeling() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 02 · Modeling results\nThin notebook: training is `python -m pm.train` (see README). Here we load the saved artifacts and inspect them."),
        code("import json, pandas as pd\nfrom IPython.display import Image, display\nfrom pm import config\nmeta = json.loads((config.MODELS_DIR / config.METADATA_FILE).read_text())\nprint('best model:', meta['best_model'], '| trained', meta['train_date'])\npd.DataFrame(meta['regression_results']).T"),
        md("## Alert classifier (fails within horizon)"),
        code("pd.DataFrame(meta['classification_results']).T"),
        code("for f in ['10_pred_vs_true_test.png','11_confusion_matrix.png','12_shap_global.png','13_shap_unit_example.png','14_cv_oof_trajectory.png']:\n    p = config.FIGURES_DIR / f\n    if p.exists(): display(Image(str(p)))"),
        md("## Business layer"),
        code("pd.DataFrame(meta['business']['strategies']).T"),
        code("for f in ['20_cost_by_strategy.png','21_threshold_sweep.png']:\n    p = config.FIGURES_DIR / f\n    if p.exists(): display(Image(str(p)))"),
    ]
    return nb


def build(execute: bool = True, which: tuple[str, ...] = ("eda", "modeling")) -> None:
    items = {"eda": ("01_eda.ipynb", eda), "modeling": ("02_modeling.ipynb", modeling)}
    for key in which:
        name, fn = items[key]
        nb = fn()
        if execute:
            ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name)


if __name__ == "__main__":
    import sys
    build(which=tuple(sys.argv[1:]) or ("eda", "modeling"))
