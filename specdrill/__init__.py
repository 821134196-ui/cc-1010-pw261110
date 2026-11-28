"""Public API for the speculative-decoding drill."""

from .batch import BatchConfig, run_batch
from .errors import (
    MainExecutorError,
    SessionCancelled,
    SinkError,
    SpecDrillError,
    UnverifiedPublishError,
)
from .executors import (
    CancellationToken,
    FakeDraftExecutor,
    FakeMainExecutor,
    World,
    token_for,
)
from .metrics import (
    BatchReport,
    CostModel,
    PublishEvent,
    RoundRecord,
    SessionResult,
    Usage,
    sum_usage,
)
from .session import (
    MainOnlyDriver,
    SessionConfig,
    SpeculativeDriver,
    run_main_only,
    run_speculative,
)
from .sink import VerifiedSink

__all__ = [
    "BatchConfig",
    "BatchReport",
    "CancellationToken",
    "CostModel",
    "FakeDraftExecutor",
    "FakeMainExecutor",
    "MainExecutorError",
    "MainOnlyDriver",
    "PublishEvent",
    "RoundRecord",
    "SessionCancelled",
    "SessionConfig",
    "SessionResult",
    "SinkError",
    "SpecDrillError",
    "SpeculativeDriver",
    "UnverifiedPublishError",
    "Usage",
    "VerifiedSink",
    "World",
    "run_batch",
    "run_main_only",
    "run_speculative",
    "sum_usage",
    "token_for",
]
