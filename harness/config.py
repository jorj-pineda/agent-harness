"""Shared application and evaluation settings. Secrets are loaded from .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, TypeAdapter, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .model_profiles import ModelProfile, ModelProfileIdentity, ProfileName
from .outcome import is_verification_command

CodingToolset = Literal["full", "whole_file", "no_plan", "no_plan_check", "whole_file_check"]
CodingPromptProfile = Literal["legacy", "compact", "direct"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Startup-only profile selection; the selected definition wins over individual settings.
    model_profiles: dict[ProfileName, ModelProfile] = Field(default_factory=dict, max_length=16)
    model_profile: ProfileName | None = None

    @model_validator(mode="before")
    @classmethod
    def apply_model_profile(cls, values: object) -> object:
        if not isinstance(values, dict) or values.get("model_profile") is None:
            return values
        if values.get("model_profile") == "":
            return {**values, "model_profile": None}
        name = TypeAdapter(ProfileName).validate_python(values["model_profile"])
        profiles = TypeAdapter(dict[ProfileName, ModelProfile]).validate_python(
            values.get("model_profiles", {})
        )
        if len(profiles) > 16:
            raise ValueError("At most 16 model profiles may be configured")
        profile = profiles.get(name)
        if profile is None:
            raise ValueError("Selected model profile is not configured")
        return {**values, **profile.settings_overrides(), "model_profiles": profiles}

    @model_validator(mode="after")
    def validate_profile_credentials(self) -> Settings:
        profile = self.selected_profile
        if profile is not None and (
            (profile.provider == "anthropic" and not self.anthropic_api_key)
            or (profile.provider == "openai" and not self.openai_api_key)
        ):
            raise ValueError("Selected model profile requires configured provider credentials")
        return self

    @model_validator(mode="after")
    def validate_planning_toolset(self) -> Settings:
        if (
            self.coding_toolset in {"no_plan", "no_plan_check", "whole_file_check"}
            and self.require_plan_before_edit
        ):
            raise ValueError("no_plan toolset cannot require_plan_before_edit")
        if (
            self.coding_toolset in {"no_plan_check", "whole_file_check"}
            and self.project_check_argv is None
        ):
            raise ValueError(f"{self.coding_toolset} requires project_check_argv")
        return self

    @property
    def selected_profile(self) -> ModelProfile | None:
        return (
            self.model_profiles.get(self.model_profile) if self.model_profile is not None else None
        )

    def profile_identity(self) -> ModelProfileIdentity | None:
        profile = self.selected_profile
        return (
            profile.identity(self.model_profile)
            if profile is not None and self.model_profile
            else None
        )

    # Providers
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_compatible_api_key: str | None = None
    openai_compatible_base_url: str | None = None
    ollama_host: str = "http://localhost:11434"
    default_provider: str = "ollama"

    # Models
    ollama_model: str = "gemma4"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_num_ctx: int | None = Field(
        default=None,
        ge=256,
        le=1_048_576,
        description="Context length requested per Ollama chat; unset uses the server default.",
    )
    ollama_think: bool | None = Field(
        default=None,
        description="Enable or disable model thinking on Ollama; unset uses the model default.",
    )
    anthropic_model: str = "claude-sonnet-4-6"
    openai_model: str = "gpt-4o-mini"
    openai_compatible_model: str | None = Field(default=None, validate_default=True)

    @field_validator("openai_compatible_base_url", "openai_compatible_model", mode="before")
    @classmethod
    def empty_compatible_setting(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("openai_compatible_base_url")
    @classmethod
    def validate_compatible_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError:
            raise ValueError("Invalid OpenAI-compatible base URL host or port") from None
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or port == 0
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)
            or "?" in value
            or "#" in value
        ):
            raise ValueError(
                "OpenAI-compatible base URL must be HTTP(S) without credentials or query"
            )
        return value.rstrip("/")

    @field_validator("openai_compatible_model")
    @classmethod
    def validate_compatible_pair(cls, value: str | None, info: ValidationInfo) -> str | None:
        if bool(info.data.get("openai_compatible_base_url")) != bool(value):
            raise ValueError("OpenAI-compatible base URL and model must be configured together")
        return value

    openai_compatible_transport: Literal["generic", "opencode_go"] = "generic"
    openai_compatible_replay_reasoning_content: bool = Field(
        default=False,
        description=(
            "Opt in to bounded assistant reasoning_content replay on compatible chat APIs. "
            "Retains plaintext continuation state in transcripts/traces; not answer text."
        ),
    )

    @field_validator("openai_compatible_transport")
    @classmethod
    def validate_compatible_transport(cls, value: str, info: ValidationInfo) -> str:
        if value == "opencode_go" and (
            not info.data.get("openai_compatible_base_url")
            or not info.data.get("openai_compatible_api_key")
        ):
            raise ValueError("Go transport requires a configured compatible endpoint/model and key")
        return value

    # Data paths
    sqlite_db_path: Path = Path("data/support.db")
    chroma_path: Path = Path("data/chroma")
    memory_db_path: Path = Path("data/memory.db")
    session_db_path: Path = Path("data/sessions.db")

    # Harness budgets
    load_root_agents: bool = Field(
        default=False,
        description="Opt-in complete root AGENTS.md injection, limited to 8 KiB UTF-8.",
    )
    max_tool_iterations: int = Field(default=8, ge=1, le=32)
    max_tool_calls_per_turn: int = Field(default=24, ge=1, le=256)
    max_turn_wall_seconds: float = Field(default=0, ge=0, le=3600)
    max_completion_tokens_per_turn: int = Field(default=0, ge=0, le=1000000)
    max_request_output_tokens: int = Field(
        default=0,
        ge=0,
        le=1_000_000,
        description="Output-token cap sent on every model request; 0 disables this cap.",
    )
    max_total_tokens_per_turn: int = Field(
        default=0,
        ge=0,
        le=100_000_000,
        description="Reported prompt + output tokens across a turn, checked with estimates.",
    )
    max_context_tokens: int = Field(
        default=0,
        ge=0,
        le=10_000_000,
        description=(
            "Harness context cap; 0 disables this cap, but explicit Ollama context still caps."
        ),
    )
    prompt_estimate_bytes_per_token: float = Field(
        default=3,
        ge=1,
        le=8,
        allow_inf_nan=False,
        description="Prompt UTF-8 byte heuristic ratio; not a tokenizer or automatic calibration.",
    )
    min_request_output_tokens: int = Field(
        default=256,
        ge=1,
        le=100_000,
        description="Stop instead of requesting fewer output tokens under context/total limits.",
    )
    max_identical_tool_calls: int = Field(default=2, ge=0, le=10)
    max_completion_retries: int = Field(default=1, ge=0, le=3)
    request_timeout_seconds: int = Field(default=60, ge=1, le=600)
    project_check_argv: list[str] | None = Field(
        default=None,
        description="Exact allowlisted command that must pass after the latest edit.",
    )

    @field_validator("project_check_argv")
    @classmethod
    def validate_project_check(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value or any(
            not token or "\n" in token or "\r" in token or "\x00" in token for token in value
        ):
            raise ValueError("Project check must be a non-empty single-line argv list")
        if not is_verification_command(value):
            raise ValueError(
                "Project check must be pytest, ruff check, mypy, or npm [--prefix DIR] "
                "run test:run, without options that can pass without checking the project"
            )
        return value

    def context_limit_for(self, provider: str) -> int:
        """Smallest positive configured cap; no discovery of backend defaults/capabilities."""
        limits = [self.max_context_tokens]
        if provider == "ollama" and self.ollama_num_ctx is not None:
            limits.append(self.ollama_num_ctx)
        return min((limit for limit in limits if limit > 0), default=0)

    # Grounding
    confidence_escalation_threshold: float = Field(default=0.55, ge=0.0, le=1.0)

    # Coding agent (Phase 4+)
    coding_prompt_profile: CodingPromptProfile = Field(
        default="legacy",
        description="Opt-in compact/direct coding prompts; tools and budgets unchanged.",
    )
    coding_toolset: CodingToolset = Field(
        default="full",
        description=(
            "whole_file omits replace_text; no_plan omits emit_plan; "
            "no_plan_check also replaces run_command with a fixed check; "
            "whole_file_check additionally omits replace_text."
        ),
    )
    read_file_default_lines: int = Field(
        default=0,
        ge=0,
        le=500,
        description="Opt-in default read_file window when end_line is absent; 0 keeps full reads. "
        "Explicit ranges and existing scan/byte/line limits remain unchanged.",
    )

    @field_validator("read_file_default_lines", mode="before")
    @classmethod
    def validate_read_window(cls, value: object) -> object:
        if isinstance(value, (bool, float)):
            raise ValueError("read_file_default_lines must be an integer")
        return value

    require_verification_before_finish: bool = Field(
        default=False,
        description="Require the configured check after file-tool edits before completion.",
    )
    enable_support_tools: bool = Field(
        default=False,
        description="Open legacy SQL/RAG resources and tools (requires seeded support DB/corpus).",
    )
    max_files_touched_per_turn: int = Field(
        default=5,
        ge=0,
        le=50,
        description="Block edits to additional distinct files at this limit (0 disables).",
    )
    require_plan_before_edit: bool = Field(
        default=False,
        description="Block file-tool edits until emit_plan succeeds in this turn.",
    )
    track_workspace_changes: bool = Field(
        default=True,
        description="Snapshot the workspace around each turn to report actual file changes.",
    )
    max_tracked_files: int = Field(default=20_000, ge=1, le=1_000_000)
    max_tracked_bytes: int = Field(default=256_000_000, ge=1, le=10_000_000_000)
    max_workspace_diff_bytes: int = Field(
        default=64_000,
        ge=0,
        le=10_000_000,
        description="Maximum UTF-8 diff content per turn; 0 disables text capture.",
    )
    max_diff_file_bytes: int = Field(default=128_000, ge=1, le=10_000_000)
    max_diff_snapshot_bytes: int = Field(default=2_000_000, ge=1, le=100_000_000)
    default_workspace_root: Path | None = Field(
        default=None,
        description="Default trusted workspace when sessions omit workspace_root; not isolation.",
    )

    # Logging
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor — pydantic-settings reads `.env` once and stays put."""
    return Settings()
