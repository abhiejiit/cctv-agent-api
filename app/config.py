"""Typed application configuration loaded from YAML with environment overrides."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from app.planning.models import IntentLabel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AVAILABLE_AGENT_TOOLS = frozenset(
    {
        "fetch_front_entrance_details",
        "fetch_parking_details",
        "get_parking_occupancy",
        "fetch_back_entrance_details",
        "fetch_common_lawn_details",
    }
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ApplicationConfig(StrictModel):
    name: str = "CCTV Finder Agent"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ServerConfig(StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    request_timeout_seconds: float = Field(default=45, gt=0, le=300)


class ApiConfig(StrictModel):
    max_message_characters: int = Field(default=2000, ge=1, le=8192)
    max_requests_per_minute: int = Field(default=30, ge=1, le=10000)
    max_concurrent_requests: int = Field(default=4, ge=1, le=256)
    admission_timeout_seconds: float = Field(default=1.0, gt=0, le=30)
    max_concurrent_agents: int = Field(default=2, ge=1, le=128)
    agent_admission_timeout_seconds: float = Field(default=1.0, gt=0, le=30)
    agent_timeout_seconds: float = Field(default=35.0, gt=0, le=300)


class BearerCredentialConfig(StrictModel):
    token_environment_variable: str = Field(min_length=1)
    user_id: str = Field(min_length=1, max_length=128)
    household_id: str = Field(min_length=1, max_length=128)
    camera_ids: list[str] = Field(min_length=1, max_length=128)


class AuthConfig(StrictModel):
    mode: Literal["development", "bearer"] = "development"
    development_user_id: str = "dev-user"
    development_household_id: str = "demo-household"
    credentials: list[BearerCredentialConfig] = Field(default_factory=list)


class GuardrailPattern(StrictModel):
    category: str = Field(min_length=1, max_length=64)
    pattern: str = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_regex(self) -> "GuardrailPattern":
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"Invalid guardrail pattern for {self.category}") from exc
        return self


class GuardrailTopic(StrictModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,31}$")
    description: str = Field(min_length=1, max_length=500)
    examples: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("examples")
    @classmethod
    def validate_topic_examples(cls, examples: list[str]) -> list[str]:
        if any(not example or len(example) > 240 for example in examples):
            raise ValueError("Guardrail topic examples must contain 1 to 240 characters")
        return examples


class LLMInputGuardrailConfig(StrictModel):
    enabled: bool = True
    policy: str = Field(min_length=1, max_length=4000)
    topics: list[GuardrailTopic] = Field(min_length=1, max_length=16)
    allow_examples: list[str] = Field(default_factory=list, max_length=12)
    max_output_tokens: int = Field(default=80, ge=16, le=256)

    @field_validator("allow_examples")
    @classmethod
    def validate_allow_examples(cls, examples: list[str]) -> list[str]:
        if any(not example or len(example) > 240 for example in examples):
            raise ValueError("Guardrail allow examples must contain 1 to 240 characters")
        return examples

    @model_validator(mode="after")
    def validate_unique_topics(self) -> "LLMInputGuardrailConfig":
        topic_names = [topic.name for topic in self.topics]
        if len(topic_names) != len(set(topic_names)):
            raise ValueError("LLM input guardrail topic names must be unique")
        return self


class GuardrailConfig(StrictModel):
    max_message_characters: int = Field(default=2000, ge=1, le=8192)
    blocked_patterns: list[GuardrailPattern] = Field(default_factory=list)
    llm_filter: LLMInputGuardrailConfig


class LLMConfig(StrictModel):
    """Generic LLM endpoint configuration with a selectable provider adapter."""

    provider: Literal["ollama", "gemini"] = "ollama"
    base_url: HttpUrl = "http://localhost:11434"
    model: str = Field(default="llama3.2:3b", min_length=1, max_length=128)
    api_key_environment_variable: str = Field(default="GEMINI_API_KEY", min_length=1, max_length=128)
    thinking_model: bool = False
    think: bool = False
    chat_path: str = "/api/chat"
    readiness_path: str = "/api/tags"
    timeout_seconds: float = Field(default=35, gt=0, le=300)
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_output_tokens: int = Field(default=128, ge=1, le=512)
    keep_alive: str = Field(default="5m", min_length=1, max_length=32)

    @model_validator(mode="before")
    @classmethod
    def set_provider_default_base_url(cls, values: object) -> object:
        if not isinstance(values, dict):
            return values
        configured = dict(values)
        if "base_url" not in configured and configured.get("provider") == "gemini":
            configured["base_url"] = "https://generativelanguage.googleapis.com/v1beta"
        return configured


class IntentAgentConfig(StrictModel):
    role: str = Field(min_length=1, max_length=160)
    goal: str = Field(min_length=1, max_length=500)
    backstory: str = Field(min_length=1, max_length=1000)
    instructions: str = Field(min_length=1, max_length=4000)
    examples: list[str] = Field(min_length=1, max_length=12)
    expected_reply: str | None = Field(default=None, min_length=1, max_length=300)
    capabilities: list[str] = Field(default_factory=list, max_length=12)
    tools_enabled: bool = False
    tools: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("tools")
    @classmethod
    def validate_unique_tools(cls, tools: list[str]) -> list[str]:
        if len(tools) != len(set(tools)):
            raise ValueError("Agent tool names must be unique")
        return tools

    @model_validator(mode="after")
    def validate_tool_configuration(self) -> "IntentAgentConfig":
        if self.tools_enabled and not self.tools:
            raise ValueError("An agent with tools_enabled must configure at least one tool")
        unknown_tools = sorted(set(self.tools) - AVAILABLE_AGENT_TOOLS)
        if unknown_tools:
            raise ValueError(f"Unknown configured tools: {', '.join(unknown_tools)}")
        return self


class CrewAIConfig(StrictModel):
    verbose: bool = False
    agents: dict[IntentLabel, IntentAgentConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_agent_set(self) -> "CrewAIConfig":
        expected = set(IntentLabel)
        configured = set(self.agents)
        if not configured:
            return self
        if configured != expected:
            missing = sorted(intent.value for intent in expected - configured)
            extra = sorted(intent.value for intent in configured - expected)
            raise ValueError(f"CrewAI agent configuration mismatch; missing={missing}, extra={extra}")
        return self


class TracingConfig(StrictModel):
    enabled: bool = True
    service_name: str = Field(default="cctv-finder-api", min_length=1, max_length=128)
    otlp_endpoint: HttpUrl = "http://localhost:4318/v1/traces"
    sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    export_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    capture_logs_in_spans: bool = True
    capture_llm_prompts: bool = False
    capture_llm_outputs: bool = False
    capture_conversation_history: bool = False
    capture_tool_inputs: bool = False
    capture_tool_outputs: bool = False


class MetricsConfig(StrictModel):
    enabled: bool = True
    auth_token_environment_variable: str | None = None


class ConversationHistoryConfig(StrictModel):
    enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_url_environment_variable: str = Field(default="CCTV_REDIS_URL", min_length=1, max_length=128)
    key_prefix: str = Field(default="cctv:conversation", min_length=1, max_length=128)
    ttl_seconds: int = Field(default=604800, ge=60, le=31536000)
    connect_timeout_seconds: float = Field(default=1.0, gt=0, le=30)
    socket_timeout_seconds: float = Field(default=1.0, gt=0, le=30)


class ObjectDetectionConfig(StrictModel):
    enabled: bool = False
    images_directory: str = "sample data"
    observations_directory: str = "data/observations"
    model_path: str = "yolo26n.pt"
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    image_extensions: list[str] = Field(default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"])
    camera_folders: dict[str, str] = Field(default_factory=dict)


class CameraIntentConfig(StrictModel):
    description: str = Field(min_length=1, max_length=500)
    aliases: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list, max_length=8)
    camera_id: str | None = None
    entities: list[str] = Field(default_factory=list)
    properties: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("examples")
    @classmethod
    def validate_examples(cls, examples: list[str]) -> list[str]:
        if any(not example or len(example) > 240 for example in examples):
            raise ValueError("Intent examples must contain 1 to 240 characters")
        return examples

    @model_validator(mode="after")
    def validate_camera_definition(self) -> "CameraIntentConfig":
        if self.camera_id is None:
            if self.entities or self.properties:
                raise ValueError("Non-camera intents cannot define camera entities or properties")
            return self

        entity_names = set(self.entities)
        if len(entity_names) != len(self.entities):
            raise ValueError("Camera entity names must be unique")
        if set(self.properties) - entity_names:
            raise ValueError("Property definitions must refer to configured entities")
        for entity, properties in self.properties.items():
            if len(set(properties)) != len(properties):
                raise ValueError(f"Properties for {entity} must be unique")
        return self


class CameraCatalog(StrictModel):
    intents: dict[IntentLabel, CameraIntentConfig]

    @model_validator(mode="after")
    def validate_intent_set(self) -> "CameraCatalog":
        expected = set(IntentLabel)
        configured = set(self.intents)
        if configured != expected:
            missing = sorted(intent.value for intent in expected - configured)
            extra = sorted(str(intent) for intent in configured - expected)
            raise ValueError(f"Camera catalog intent mismatch; missing={missing}, extra={extra}")
        without_examples = sorted(
            intent.value for intent, definition in self.intents.items() if not definition.examples
        )
        if without_examples:
            raise ValueError(f"Every configured intent must include examples: {without_examples}")
        return self


class AppSettings(StrictModel):
    application: ApplicationConfig = Field(default_factory=ApplicationConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    guardrail_llm: LLMConfig = Field(default_factory=LLMConfig)
    crewai: CrewAIConfig
    agent_config_file: str = "configs/agent.yaml"
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    conversation_history: ConversationHistoryConfig = Field(default_factory=ConversationHistoryConfig)
    object_detection: ObjectDetectionConfig = Field(default_factory=ObjectDetectionConfig)
    camera_catalog_file: str = "configs/cameras.yaml"
    camera_catalog: CameraCatalog | None = None

    @model_validator(mode="after")
    def validate_auth_mode(self) -> "AppSettings":
        if self.auth.mode == "development" and self.application.environment == "production":
            raise ValueError("Development header authentication is forbidden in production")
        if self.auth.mode == "bearer" and not self.auth.credentials:
            raise ValueError("Bearer authentication requires at least one configured credential")
        return self


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _apply_environment_overrides(raw: dict) -> dict:
    """Apply a small, explicit set of deployment overrides without hiding config."""
    data = {**raw}
    data["application"] = dict(data.get("application", {}))
    data["llm"] = dict(data.get("llm", {}))
    data["guardrail_llm"] = dict(data.get("guardrail_llm", {}))
    data["tracing"] = dict(data.get("tracing", {}))
    data["conversation_history"] = dict(data.get("conversation_history", {}))

    environment = os.getenv("CCTV_ENVIRONMENT")
    if environment:
        data["application"]["environment"] = environment

    for prefix, key in (("CCTV_LLM", "llm"), ("CCTV_GUARDRAIL_LLM", "guardrail_llm")):
        for suffix, config_key in (
            ("PROVIDER", "provider"),
            ("BASE_URL", "base_url"),
            ("MODEL", "model"),
            ("API_KEY_ENVIRONMENT_VARIABLE", "api_key_environment_variable"),
        ):
            environment_value = os.getenv(f"{prefix}_{suffix}")
            if environment_value:
                data[key][config_key] = environment_value

    tracing_enabled = os.getenv("CCTV_TRACING_ENABLED")
    if tracing_enabled is not None:
        data["tracing"]["enabled"] = tracing_enabled.strip().lower() in {"1", "true", "yes", "on"}

    otlp_endpoint = os.getenv("CCTV_OTLP_ENDPOINT")
    if otlp_endpoint:
        data["tracing"]["otlp_endpoint"] = otlp_endpoint

    redis_url_env_name = data["conversation_history"].get(
        "redis_url_environment_variable", "CCTV_REDIS_URL"
    )
    redis_url = os.getenv(redis_url_env_name)
    if redis_url:
        data["conversation_history"]["redis_url"] = redis_url

    capture_overrides = {
        "CCTV_TRACE_CAPTURE_LOGS": "capture_logs_in_spans",
        "CCTV_TRACE_CAPTURE_LLM_PROMPTS": "capture_llm_prompts",
        "CCTV_TRACE_CAPTURE_LLM_OUTPUTS": "capture_llm_outputs",
        "CCTV_TRACE_CAPTURE_CONVERSATION_HISTORY": "capture_conversation_history",
        "CCTV_TRACE_CAPTURE_TOOL_INPUTS": "capture_tool_inputs",
        "CCTV_TRACE_CAPTURE_TOOL_OUTPUTS": "capture_tool_outputs",
    }
    for environment_name, config_name in capture_overrides.items():
        environment_value = os.getenv(environment_name)
        if environment_value is not None:
            data["tracing"][config_name] = environment_value.strip().lower() in {
                "1", "true", "yes", "on"
            }

    return data


def load_settings(config_path: str | Path | None = None) -> AppSettings:
    """Load and validate application and camera configuration."""
    configured_path = config_path or os.getenv("CCTV_CONFIG_FILE", "configs/app.yaml")
    app_path = _resolve_path(configured_path)
    if not app_path.is_file():
        raise FileNotFoundError(f"Application config file not found: {app_path}")

    raw_config = yaml.safe_load(app_path.read_text(encoding="utf-8")) or {}
    settings = AppSettings.model_validate(_apply_environment_overrides(raw_config))

    agents_path = _resolve_path(settings.agent_config_file)
    if not agents_path.is_file():
        raise FileNotFoundError(f"Agent configuration file not found: {agents_path}")
    agents_data = yaml.safe_load(agents_path.read_text(encoding="utf-8")) or {}
    if not isinstance(agents_data, dict):
        raise ValueError("Agent configuration file must contain a YAML object")
    configured_crewai = {
        **settings.crewai.model_dump(),
        "agents": agents_data.get("agents", {}),
    }

    cameras_path = _resolve_path(settings.camera_catalog_file)
    if not cameras_path.is_file():
        raise FileNotFoundError(f"Camera catalog file not found: {cameras_path}")
    camera_data = yaml.safe_load(cameras_path.read_text(encoding="utf-8")) or {}
    settings = AppSettings.model_validate(
        {
            **settings.model_dump(),
            "crewai": configured_crewai,
            "camera_catalog": CameraCatalog.model_validate(camera_data),
        }
    )

    if settings.auth.mode == "bearer":
        missing = [
            credential.token_environment_variable
            for credential in settings.auth.credentials
            if not os.getenv(credential.token_environment_variable)
        ]
        if missing:
            raise ValueError(f"Missing bearer token environment variables: {', '.join(missing)}")
        configured_camera_ids = {
            definition.camera_id
            for definition in settings.camera_catalog.intents.values()
            if definition.camera_id is not None
        }
        invalid_camera_ids = sorted(
            {
                camera_id
                for credential in settings.auth.credentials
                for camera_id in credential.camera_ids
                if camera_id not in configured_camera_ids
            }
        )
        if invalid_camera_ids:
            raise ValueError(f"Unknown camera ids in auth configuration: {', '.join(invalid_camera_ids)}")

    if settings.application.environment == "production" and settings.metrics.enabled:
        metrics_token_name = settings.metrics.auth_token_environment_variable
        if not metrics_token_name or not os.getenv(metrics_token_name):
            raise ValueError(
                "Production metrics require a configured authentication token environment variable"
            )

    return settings
