"""DuckDB RLVR environments (optional extra ``tenet-lab[envs]``).

Heavy DuckDB/sqlglot-backed modules are loaded lazily via PEP 562 so the
``sml.envs.unslop_rubric`` symbols stay importable without duckdb/sqlglot.
"""

import importlib
from typing import Any

# From unslop_rubric module (eager: no duckdb/sqlglot dependency)
from sml.envs.unslop_rubric import (
    REFUSAL_DISCLAIMERS as REFUSAL_DISCLAIMERS,
)
from sml.envs.unslop_rubric import (
    SLOP_PHRASES as SLOP_PHRASES,
)
from sml.envs.unslop_rubric import (
    TENET_UNSLOP_SCENARIOS as TENET_UNSLOP_SCENARIOS,
)
from sml.envs.unslop_rubric import (
    TenetUnslopRubric as TenetUnslopRubric,
)
from sml.envs.unslop_rubric import (
    UnslopPromptSpec as UnslopPromptSpec,
)
from sml.envs.unslop_rubric import (
    UnslopScoreBreakdown as UnslopScoreBreakdown,
)
from sml.envs.unslop_rubric import (
    score_unslop_response as score_unslop_response,
)

# PEP 562 lazy exports for duckdb/sqlglot-backed modules
_LAZY_ENV_EXPORTS: dict[str, str] = {
    "IncidentScenario": "sml.envs.scenarios",
    "PlantedConfounder": "sml.envs.scenarios",
    "RootCauseCategory": "sml.envs.scenarios",
    "SplitType": "sml.envs.scenarios",
    "generate_counterfactual_scenarios": "sml.envs.scenarios",
    "generate_multidomain_incident_scenarios": "sml.envs.scenarios",
    "materialize_scenario_duckdb": "sml.envs.scenarios",
    "materialize_multidomain_duckdb": "sml.envs.scenarios",
    "build_scenario": "sml.envs.scenarios",
    "build_multidomain_scenario": "sml.envs.scenarios",
    "RewardBreakdown": "sml.envs.rubric",
    "Rubric": "sml.envs.rubric",
    "StatefulToolEnv": "sml.envs.tool_env",
    "run_oracle_episode": "sml.envs.tool_env",
    "run_lazy_guess_episode": "sml.envs.tool_env",
    "run_unsafe_sql_episode": "sml.envs.tool_env",
    "load_environment": "sml.envs.tool_env",
    "extract_sql_ast_features": "sml.envs.sql_guard",
    "validate_readonly_sql": "sml.envs.sql_guard",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_ENV_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        mod = importlib.import_module(_LAZY_ENV_EXPORTS[name])
    except ImportError as exc:
        raise ImportError("Install tenet-lab[envs] for DuckDB RLVR environments") from exc
    return getattr(mod, name)


# Define __all__ to make these available when importing with *
__all__ = [
    "IncidentScenario",
    "PlantedConfounder",
    "RootCauseCategory",
    "SplitType",
    "generate_counterfactual_scenarios",
    "generate_multidomain_incident_scenarios",
    "materialize_scenario_duckdb",
    "materialize_multidomain_duckdb",
    "build_scenario",
    "build_multidomain_scenario",
    "RewardBreakdown",
    "Rubric",
    "StatefulToolEnv",
    "run_oracle_episode",
    "run_lazy_guess_episode",
    "run_unsafe_sql_episode",
    "load_environment",
    "extract_sql_ast_features",
    "validate_readonly_sql",
    "SLOP_PHRASES",
    "REFUSAL_DISCLAIMERS",
    "UnslopPromptSpec",
    "UnslopScoreBreakdown",
    "TENET_UNSLOP_SCENARIOS",
    "TenetUnslopRubric",
    "score_unslop_response",
]
