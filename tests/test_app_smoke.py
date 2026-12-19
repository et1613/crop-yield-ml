"""Streamlit sayfalarının hatasız açıldığını doğrular (AppTest).

Veri veya model dosyaları yoksa sayfalar çökmek yerine st.error mesajı göstermelidir.
"""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import CLEAN_CSV, MODELS_DIR, RAW_CSV, REPORTS_DIR, ROOT

PAGES = ["app/Tahmin.py", "app/pages/2_İklim_Senaryosu.py",
         "app/pages/3_Model_Karşılaştırma.py", "app/pages/4_Veri_Keşfi.py"]
READY = (RAW_CSV.exists() or CLEAN_CSV.exists()) and (REPORTS_DIR / "metrics.json").exists() and (MODELS_DIR / "best_model.joblib").exists()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    if not READY:
        assert len(at.error) >= 1  # eksik veri/model için kullanıcıya mesaj
