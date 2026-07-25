"""Fusion Workflow — model-agnostic intelligent routing + weighted ensemble on LiteLLM.

Core package re-exports all public API from fusion.core for backward compatibility.
For advanced features, install fusion[advanced] and import from fusion.advanced.*.
"""

__version__ = "0.1.0"

# Re-export core API for backward compatibility (fusion.X still works)
from fusion.core.classifier import (  # noqa: F401
    ClassificationResult,
    classify,
    classify_with_prefilter,
)
from fusion.core.config import (  # noqa: F401
    CATEGORY_CONFIGS,
    DEFAULT_WEIGHTS,
    Category,
    CategoryConfig,
    Complexity,
    CostBudget,
    JudgeType,
    ModelWeight,
    RoutingDecision,
    get_model_weight,
    get_quick_complexity,
    get_routing,
    resolve_category,
    settings,
)
from fusion.core.fusion_engine import estimate_run, run_fusion  # noqa: F401
from fusion.core.llm import call_many, call_model  # noqa: F401
from fusion.core.models import CostEstimate, FusionResult, RoutingInfo  # noqa: F401
from fusion.core.utils import configure_logging  # noqa: F401
