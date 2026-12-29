"""SageMaker PyTorch inference hooks for the run exported by launch.py."""
import json
from pathlib import Path

from pragmatiq.inference.serve.runtime import load


def model_fn(model_dir):
    return load(Path(model_dir) / "run_dir")


def input_fn(request_body, content_type):
    if content_type != "application/json":
        raise ValueError("Send application/json")
    return json.loads(request_body)


def predict_fn(records, runtime):
    return runtime.embed(records).tolist()


def output_fn(embeddings, accept):
    return json.dumps({"embeddings": embeddings})
