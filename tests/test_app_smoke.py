"""Smoke test verifying the Streamlit dashboard renders without runtime errors."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_renders_without_exception():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5

    # Step simulation several times and confirm charts/analytics stay exception-free
    step_btn = next(b for b in at.button if b.label == "Step Frame")
    for _ in range(3):
        step_btn.click().run()
    assert not at.exception
