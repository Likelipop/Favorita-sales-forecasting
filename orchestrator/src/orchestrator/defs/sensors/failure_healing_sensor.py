import dagster as dg


@dg.sensor(target=None)
def failure_healing_sensor(context: dg.SensorEvaluationContext) -> dg.SensorResult:
    return dg.SensorResult()
