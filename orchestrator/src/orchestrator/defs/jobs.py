import dagster as dg

from orchestrator.defs.training.arena import train_model_arena
from orchestrator.defs.training.champion import champion_gate


@dg.job
def jobs():
    pass


initial_benchmark_job = dg.define_asset_job(
    name="initial_benchmark_job",
    selection=[train_model_arena, champion_gate],
    description="Act 1: train 5-model arena on baseline + promote @champion",
)
