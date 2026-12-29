"""Compare served embeddings with a CPU reference and score a separate, labelled holdout."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import tarfile
from urllib.parse import urlsplit

import numpy as np


def delete_workshop_endpoint(sm, name):
    """Release only the three same-named resources from one notebook 03 deployment."""
    from botocore.exceptions import ClientError

    if not re.fullmatch(r"pragma-host-[0-9a-f]{12}", name):
        raise ValueError("Use the exact pragma-host name printed by the deploy cell.")

    def if_present(operation, **kwargs):
        try:
            return operation(**kwargs)
        except ClientError as error:
            details = error.response["Error"]
            missing = ("could not find", "does not exist", "not found", "cannot find")
            if details["Code"] in {"ResourceNotFound", "ResourceNotFoundException"}:
                return None
            if details["Code"] == "ValidationException" and any(s in details["Message"].lower() for s in missing):
                return None
            raise

    endpoint = if_present(sm.describe_endpoint, EndpointName=name)
    if endpoint:
        if endpoint["EndpointStatus"] != "Deleting":
            if_present(sm.delete_endpoint, EndpointName=name)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 90})
    if_present(sm.delete_endpoint_config, EndpointConfigName=name)
    if_present(sm.delete_model, ModelName=name)


def reference_vectors(s3, model_archive, records):
    from pragmatiq.inference.serve.runtime import load

    uri = urlsplit(model_archive)
    with TemporaryDirectory(prefix="pragma-reference-") as folder:
        root = Path(folder)
        archive = root / "model.tar.gz"
        s3.download_file(uri.netloc, uri.path.lstrip("/"), str(archive))
        with tarfile.open(archive, "r:gz") as tar:
            files = [m for m in tar if m.isfile() and m.name.removeprefix("./").startswith("run_dir/")]
            tar.extractall(root, members=files, filter="data")
        runtime = load(root / "run_dir", device="cpu")
        return np.asarray(runtime.embed(records), dtype=np.float32)


def compare_labels(vectors, sample):
    """Fit two class centroids on calibration users and evaluate only the held-out users."""
    if not sample["labels"]:
        return {"calibration_users": 0, "holdout_users": 0, "accuracy": None, "balanced_accuracy": None,
                "majority_accuracy": None, "confusion_matrix": None, "example_pairs": []}
    labels = np.asarray(sample["labels"], dtype=int)
    fit = np.asarray(sample["calibration"], dtype=int)
    test = np.asarray(sample["holdout"], dtype=int)
    means = np.stack([vectors[fit[labels[fit] == label]].mean(axis=0) for label in (0, 1)])
    distances = ((vectors[test, None, :] - means[None, :, :]) ** 2).sum(axis=2)
    predicted = distances.argmin(axis=1)
    observed = labels[test]
    baseline = int(np.bincount(labels[fit]).argmax())
    matrix = [[int(np.sum((observed == actual) & (predicted == guess))) for guess in (0, 1)] for actual in (0, 1)]
    return {"calibration_users": len(fit), "holdout_users": len(test),
            "accuracy": float(np.mean(predicted == observed)),
            "balanced_accuracy": float(np.mean([np.mean(predicted[observed == c] == c) for c in (0, 1)])),
            "majority_accuracy": float(np.mean(observed == baseline)), "confusion_matrix": matrix,
            "example_pairs": list(zip(observed[:6].tolist(), predicted[:6].tolist()))}


def check_endpoint(endpoint, sample, reference, batch_size=4):
    records = sample["records"]

    def invoke(batch):
        response = endpoint.invoke(body=json.dumps(batch).encode(), content_type="application/json",
                                   accept="application/json")
        return np.asarray(json.load(response.body)["embeddings"], dtype=np.float32)

    latency = []
    vectors = []
    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]
        start = perf_counter()
        value = invoke(batch)
        latency.append(round((perf_counter() - start) * 1000))
        if value.ndim != 2 or len(value) != len(batch) or not np.isfinite(value).all():
            raise ValueError("Endpoint returned an invalid embedding batch")
        vectors.append(value)
    vectors = np.vstack(vectors)
    np.testing.assert_allclose(invoke(records[:1])[0], vectors[0], rtol=0.002, atol=0.002)
    error = float(np.max(np.abs(vectors[:len(reference)] - reference)))
    np.testing.assert_allclose(vectors[:len(reference)], reference, rtol=0.002, atol=0.002)
    return {"width": int(vectors.shape[1]), "users": len(records), "latency_ms": latency,
            "reference_users": len(reference), "reference_max_abs_error": error,
            **compare_labels(vectors, sample)}


def test_host(*, name, model_archive, image, host_type, role, sample, reference):
    """Create one real endpoint, compare its responses, then release the three test resources."""
    from sagemaker.core.resources import Endpoint, EndpointConfig, Model
    from sagemaker.core.shapes import ContainerDefinition, ProductionVariant

    container = ContainerDefinition(image=image, model_data_url=model_archive, environment={
        "SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
        "SAGEMAKER_MODEL_SERVER_WORKERS": "1", "TS_DEFAULT_WORKERS_PER_MODEL": "1",
        "PRAGMATIQ_INFERENCE_PRECISION": "fp32",
    })
    variant = ProductionVariant(variant_name="AllTraffic", model_name=name, instance_type=host_type,
                                initial_instance_count=1, initial_variant_weight=1)
    model = config = endpoint = None
    start = perf_counter()
    try:
        model = Model.create(model_name=name, primary_container=container, execution_role_arn=role)
        config = EndpointConfig.create(endpoint_config_name=name, production_variants=[variant])
        endpoint = Endpoint.create(endpoint_name=name, endpoint_config_name=name)
        print("Endpoint:", name, flush=True)
        endpoint.wait_for_status("InService", poll=15, timeout=1200)
        metrics = check_endpoint(endpoint, sample, reference)
    finally:
        try:
            if endpoint is not None:
                endpoint.delete()
                endpoint.wait_for_delete(poll=10, timeout=900)
                print("Deleted endpoint:", name, flush=True)
        finally:
            try:
                if config is not None:
                    config.delete()
            finally:
                if model is not None:
                    model.delete()
    return {**metrics, "host": host_type, "endpoint": name, "endpoint_deleted": True,
            "create_to_cleanup_seconds": round(perf_counter() - start)}


def test_registered_version(registration, registry_name, execution_id, output_bucket, role, image):
    """Run the pipeline's final acceptance step on its own registered artifact."""
    import boto3
    from uuid import uuid4
    from pragma_sm.evaluation_data import synthetic_examples
    from serving.package import package_registered_model

    model_uri = f"models:/{registry_name}/{registration['version']}"
    s3 = boto3.client("s3")
    name = f"pragma-host-{uuid4().hex[:12]}"
    archive = package_registered_model(s3, model_uri, f"s3://{output_bucket}/hosting/{name}/model.tar.gz")
    sample = synthetic_examples()
    reference = reference_vectors(s3, archive, sample["records"][:3])
    receipt = test_host(name=name, model_archive=archive, image=image, host_type="ml.m5.xlarge",
                        role=role, sample=sample, reference=reference)
    receipt.update(registry_version=model_uri, run_id=registration["run_id"], execution=execution_id,
                   data_source="synthetic", seed=7823)
    key = f"pipeline-runs/{execution_id}/hosting-test.json"
    s3.put_object(Bucket=output_bucket, Key=key, Body=json.dumps(receipt).encode())
    return f"s3://{output_bucket}/{key}"
