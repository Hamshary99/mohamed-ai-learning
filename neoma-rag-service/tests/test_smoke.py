from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_hello_world() -> None:
    """Verify pytest runs cleanly in the project skeleton."""
    assert 1 + 1 == 2


def test_sources_yaml_is_valid() -> None:
    """Verify the declarative source registry parses and obeys crawl politeness rules."""
    sources_path = PROJECT_ROOT / "src" / "crawler" / "sources.yaml"
    assert sources_path.exists(), "src/crawler/sources.yaml must exist"

    config = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    assert config["crawler"]["respect_robots_txt"] is True
    assert config["crawler"]["crawl_delay_seconds"] >= 20
    assert len(config["slices"]) >= 3


def test_env_example_exists_and_has_no_secrets() -> None:
    """Verify .env.example exists and does not accidentally contain live API keys."""
    env_example = PROJECT_ROOT / ".env.example"
    assert env_example.exists(), ".env.example must exist"

    content = env_example.read_text(encoding="utf-8")
    api_key_lines = [
        line.strip()
        for line in content.splitlines()
        if "_API_KEY=" in line and not line.strip().startswith("#")
    ]
    assert len(api_key_lines) >= 5, "Expected role-based *_API_KEY entries in .env.example"
    for line in api_key_lines:
        key, value = line.split("=", 1)
        assert value.strip() == "", f"{key} must be empty in .env.example"
