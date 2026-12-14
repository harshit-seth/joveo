import pytest

import main


def test_cli_fails_before_model_start_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("OPENWEBNINJA_API_KEY", raising=False)
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.setattr(main.sys, "argv", ["main.py"])
    monkeypatch.setattr(
        main, "build_graph",
        lambda: pytest.fail("Graph should not start without the API key"),
    )

    with pytest.raises(RuntimeError, match="OPENWEBNINJA_API_KEY is missing"):
        main.main()
