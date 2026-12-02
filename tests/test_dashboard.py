"""Dashboard smoke test using Streamlit's headless AppTest."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from pm import config

pytestmark = pytest.mark.skipif(not (config.REPORTS_DIR / config.TEST_PREDICTIONS_FILE).exists(), reason="artifacts missing")


def test_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(str(config.PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    for page in ["Unit detail", "Alert list", "Cost savings"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
