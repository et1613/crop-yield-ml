"""Repodaki çıktıların bütünlüğü: metrics.json ↔ model dosyaları, README ve rapordaki sayılar, repo hijyeni.

Bu testler eğitim yapmaz; repoya konan dosyaları (models/, reports/metrics.json, README.md, reports/rapor.docx)
birbiriyle karşılaştırır. Model yeniden eğitilip dokümanlar güncellenmezse burada yakalanır.
"""
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import joblib
import pytest

from src.config import CLEAN_CSV, MODELS_DIR, RAW_CSV, REPORTS_DIR, ROOT, TARGET

METRICS = REPORTS_DIR / "metrics.json"
READY = METRICS.exists() and (RAW_CSV.exists() or CLEAN_CSV.exists())
needs_artifacts = pytest.mark.skipif(not READY, reason="metrics.json veya veri yok")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _report() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


def _tr(value: float, decimals: int = 3) -> str:
    """Dokümanlardaki biçim: ondalık virgül, eksi işareti '−'."""
    from app.utils import format_tr

    return format_tr(value, decimals).replace("-", "−")


@needs_artifacts
def test_metrics_json_schema_and_cv_based_selection():
    from app.utils import REPORT_KEYS
    from src.train import MODEL_NAMES

    report = _report()
    assert set(REPORT_KEYS) <= set(report)
    tuned = {m["model"]: m for m in report["models"] if m["variant"] == "tuned"}
    assert set(tuned) == set(MODEL_NAMES)
    for row in report["models"]:
        assert {"model", "variant", "r2", "mae", "rmse", "cv_rmse", "best_params", "fit_seconds"} <= set(row)
    assert report["selection_metric"] == "cv_rmse"
    assert report["best_model"] == min(tuned, key=lambda m: float(tuned[m]["cv_rmse"]))  # test değil CV ile seçim


@needs_artifacts
def test_committed_metrics_reproduce_from_committed_models():
    """metrics.json'daki test skorları, repodaki model dosyalarıyla bugün yeniden hesaplanınca aynı çıkar."""
    from src.data import load_clean, temporal_split
    from src.evaluate import regression_metrics
    from src.train import FEATURES

    report = _report()
    _, test = temporal_split(load_clean())
    assert [int(test["Year"].min()), int(test["Year"].max())] == report["test_years"]
    for row in (r for r in report["models"] if r["variant"] == "tuned"):
        model = joblib.load(MODELS_DIR / f"{row['model']}.joblib")
        got = regression_metrics(test[TARGET], model.predict(test[FEATURES]))
        for key in ("r2", "mae", "rmse"):
            assert got[key] == pytest.approx(row[key], rel=1e-9), (row["model"], key)


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8").replace("*", "")


def _docx_lines(path) -> list[str]:
    """Word belgesindeki tablo satırları ('a | b | c') ve paragraflar; Word'ün metni parçalara bölmesinden etkilenmez."""
    root = ET.fromstring(zipfile.ZipFile(path).read("word/document.xml"))

    def text(element):
        return "".join(t.text or "" for t in element.iter(W + "t"))

    rows = [" | ".join(text(cell) for cell in row.findall(W + "tc")) for row in root.iter(W + "tr")]
    return rows + [text(p) for p in root.iter(W + "p")]


@needs_artifacts
def test_readme_numbers_match_metrics():
    report, readme = _report(), _readme()
    for row in (r for r in report["models"] if r["variant"] == "tuned"):
        cells = f"{_tr(float(row['cv_rmse']))} | {_tr(row['r2'])} | {_tr(row['mae'])} | {_tr(row['rmse'])}"
        assert cells in readme, (row["model"], cells)
    naive = {b["baseline"]: b for b in report["baselines"]}["persistence"]
    assert f"{_tr(naive['r2'])} | {_tr(naive['mae'])} | {_tr(naive['rmse'])}" in readme
    unseen = {u["model"]: u for u in report["unseen_country"]}
    assert f"R² {_tr(unseen['random_forest']['r2'], 2)}" in readme


REPORT_DOCX = REPORTS_DIR / "rapor.docx"


@needs_artifacts
@pytest.mark.skipif(not REPORT_DOCX.exists(), reason="rapor.docx yok")
def test_report_docx_numbers_match_metrics():
    """Word raporundaki sonuç tabloları metrics.json ile aynı: test, naif, bootstrap, yıllık hata, yeni ülkeler."""
    report, lines = _report(), _docx_lines(REPORT_DOCX)
    text = "\n".join(lines)
    expected = [f"{_tr(m['r2'])} | {_tr(m['mae'])} | {_tr(m['rmse'])}" for m in report["models"] if m["variant"] == "tuned"]
    expected += [f"{_tr(b['r2'])} | {_tr(b['mae'])} | {_tr(b['rmse'])}" for b in report["baselines"]]
    expected += [f"{_tr(u['r2'])} | {_tr(u['mae'])} | {_tr(u['rmse'])}" for u in report["unseen_country"]]
    expected += [f"[{_tr(b['ci_low'])}; {_tr(b['ci_high'])}]" for b in report["bootstrap"]]
    per_year = {}
    for row in report["per_year"]:
        per_year.setdefault(row["model"], []).append(_tr(row["rmse"]))
    expected += [" | ".join(values) for values in per_year.values()]
    missing = [value for value in expected if value not in text]
    assert not missing, missing


def test_gitignore_blocks_secrets_raw_data_venv_and_office_lock_files():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in ("data/raw/", ".venv/", "kaggle.json", ".env", ".streamlit/secrets.toml", "~$*"):
        assert pattern in ignored, pattern


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git deposu yok")
def test_tracked_files_have_no_secrets_raw_data_or_oversized_binaries():
    """GitHub 50 MB'ta uyarır, 100 MB'ta reddeder; ham veri ve gizli anahtarlar hiçbir zaman izlenmez."""
    out = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files", "-z"], cwd=ROOT,
                         capture_output=True, check=True).stdout.decode("utf-8")
    for name in filter(None, out.split("\0")):
        assert not name.startswith(("data/raw/", ".venv/")), name
        assert name.rsplit("/", 1)[-1] not in {"kaggle.json", ".env", "secrets.toml"}, name
        path = ROOT / name
        if path.exists():
            assert path.stat().st_size < 50 * 1024 * 1024, name
