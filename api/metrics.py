from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Histogram, generate_latest

REQUEST_LATENCY = Histogram(
    "request_latency_seconds", "HTTP request latency", ["route", "method", "status"],
    buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5),
)
BATCH_SIZE = Histogram("batch_size", "Texts per engine call", buckets=(1, 2, 4, 8, 16, 24, 32, 64))
QUEUE_DEPTH = Gauge("batcher_queue_depth", "Texts waiting in the batcher queue")
INFERENCE_TIME = Histogram(
    "inference_seconds", "Engine time per batch", buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
