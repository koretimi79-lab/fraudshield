from streamlit.testing.v1 import AppTest

from fraudshield.data import ROOT


def test_dashboard_replays_transactions(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "250"
