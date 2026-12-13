import dagster as dg


@dg.sensor(target=None)
def drift_retrain_sensor(context: dg.SensorEvaluationContext) -> dg.SensorResult:
    return dg.SensorResult()
