"""Pydantic models for SYNTHETIC agent traces and per-tool argument schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

StepKind = Literal["tool_call", "observation", "final"]
FailureMode = Literal[
    "success",
    "ungrounded_success",
    "loop",
    "schema_invalid",
    "premature_stop",
    "cost_blowup",
    "tool_error_ignored",
    "answer_mismatch",
]


class LookupTableArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(min_length=1)
    key: str = Field(min_length=1)


class RunSqlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(min_length=1)

    @field_validator("sql")
    @classmethod
    def select_only(cls, value: str) -> str:
        stripped = value.strip().rstrip(";").strip()
        if not stripped.lower().startswith("select"):
            raise ValueError("run_sql accepts a single SELECT statement")
        if ";" in stripped:
            raise ValueError("run_sql accepts a single SELECT statement")
        return value


class DescribeMetricArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric: str = Field(min_length=1)


class FetchDocArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "lookup_table": LookupTableArgs,
    "run_sql": RunSqlArgs,
    "describe_metric": DescribeMetricArgs,
    "fetch_doc": FetchDocArgs,
}


class TraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    i: int = Field(ge=0)
    kind: StepKind
    tool: str | None = None
    args: dict[str, Any] | None = None
    ok: bool | None = None
    content: str | None = None
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)


class TraceSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    task: str
    required_tools: list[str]
    allowed_tools: list[str]
    gold_answer: str
    gold_mode: FailureMode
    steps: list[TraceStep]


def validate_tool_args(tool: str, args: dict[str, Any] | None) -> list[str]:
    """Return human-readable schema errors for one tool call. Empty list means valid."""
    if tool not in TOOL_ARG_MODELS:
        return [f"unknown tool: {tool}"]
    if args is None:
        return ["missing args"]
    try:
        TOOL_ARG_MODELS[tool].model_validate(args)
    except ValidationError as exc:
        return [err["msg"] for err in exc.errors()]
    return []
