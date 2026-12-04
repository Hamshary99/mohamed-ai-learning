"""crawler/config.py - Typed loader for crawler/sources.yaml."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_SOURCES_PATH = Path(__file__).resolve().parent / "sources.yaml"


class CrawlerSettings(BaseModel):
    sitemap_url: str
    crawl_delay_seconds: float = Field(ge=0)
    respect_robots_txt: bool = True
    user_agent: str
    allowed_hosts: list[str] = Field(min_length=1)
    language_by_host: dict[str, str] = Field(default_factory=dict)


class CleaningSettings(BaseModel):
    strip_personal_emails: bool = True
    strip_phone_numbers: bool = True
    allowed_institutional_emails: list[str] = Field(default_factory=list)


class SliceConfig(BaseModel):
    id: str
    priority: int = Field(ge=1, le=3)
    source_type: str
    doc_type: str
    format: Literal["html", "pdf"]
    discovery: Literal["sitemap", "linked_from_slices", "seed_urls"]
    include_patterns: list[str] = Field(default_factory=list)
    parent_slices: list[str] = Field(default_factory=list)
    file_extensions: list[str] = Field(default_factory=list)
    render_js: bool = False
    contains_personal_data: bool = False
    strip_selectors: list[str] = Field(default_factory=list)
    max_pages: int = Field(gt=0)


class SourcesConfig(BaseModel):
    crawler: CrawlerSettings
    global_excludes: list[str] = Field(default_factory=list)
    cleaning: CleaningSettings = Field(default_factory=CleaningSettings)
    slices: list[SliceConfig] = Field(min_length=1)

    def get_slice(self, slice_id: str) -> SliceConfig:
        """Return a single slice by id, or raise ValueError if unknown."""
        for slice_cfg in self.slices:
            if slice_cfg.id == slice_id:
                return slice_cfg
        valid_ids = [s.id for s in self.slices]
        raise ValueError(f"Unknown slice {slice_id!r}. Valid slices: {valid_ids}")


def load_sources(path: Path | str = DEFAULT_SOURCES_PATH) -> SourcesConfig:
    """Read and validate a sources.yaml file into a SourcesConfig object."""
    file_path = Path(path)
    raw_data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    return SourcesConfig.model_validate(raw_data)
