from typing import Any

import dagster as dg

from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY


@dg.asset(retry_policy=INFRA_RETRY_POLICY)
def silver_favorita(
    context: dg.AssetExecutionContext,
    raw_favorita: dict[str, Any],
) -> dg.MaterializeResult: ...
