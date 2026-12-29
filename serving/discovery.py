"""Find the Pragma checkpoint produced by one of the two training notebooks."""
import re

from botocore.exceptions import ClientError
from mlflow.exceptions import MlflowException


def discover_model(sm, mlflow_client, registry_name, allowed_machines, path="either"):
    prefixes = {"remote": ("pragma-remote-",), "modeltrainer": ("pragma-1n-", "pragma-2n-")}
    if path not in {"either", *prefixes}:
        raise ValueError("Choose either, remote or modeltrainer")
    choices = prefixes if path == "either" else {path: prefixes[path]}

    def describe(name):
        launcher = next((key for key, values in choices.items()
                         if any(re.match(re.escape(prefix) + r"\d{4}-", name) for prefix in values)), None)
        if launcher is None:
            return None
        try:
            job = sm.describe_training_job(TrainingJobName=name)
        except ClientError as error:
            if error.response["Error"]["Code"] in {"ResourceNotFound", "ResourceNotFoundException"}:
                return None
            raise
        if (job["TrainingJobStatus"] == "Completed" and job["ResourceConfig"]["InstanceType"] in allowed_machines
                and job.get("ModelArtifacts", {}).get("S3ModelArtifacts")):
            return {"launcher": launcher, "job": job, "model_uri": None, "run_id": None}

    try:
        versions = mlflow_client.search_model_versions(f"name = '{registry_name}'")
        for version in sorted(versions, key=lambda v: int(v.version), reverse=True):
            run = mlflow_client.get_run(version.run_id)
            if run.info.status != "FINISHED" or run.data.tags.get("framework") == "pytorch-native":
                continue
            keys = sorted((k for k in run.data.tags if re.fullmatch(r"sagemaker_job\.\d+", k)),
                          key=lambda k: int(k.split(".")[-1]), reverse=True)
            for key in keys:
                found = describe(run.data.tags[key])
                if found:
                    return {**found, "model_uri": f"models:/{registry_name}/{version.version}", "run_id": version.run_id}
    except MlflowException as error:
        print("Registry lookup:", error.error_code, "| checking completed training jobs")

    candidates = []
    for values in choices.values():
        for prefix in values:
            pages = sm.get_paginator("list_training_jobs").paginate(
                NameContains=prefix, StatusEquals="Completed", SortBy="CreationTime", SortOrder="Descending",
                PaginationConfig={"PageSize": 100})
            found = next((record for page in pages for item in page["TrainingJobSummaries"]
                          if (record := describe(item["TrainingJobName"]))), None)
            if found:
                candidates.append(found)
    if not candidates:
        raise ValueError("Complete the GPU training call in notebook 01 or 02, then rerun this cell.")
    return max(candidates, key=lambda result: result["job"]["CreationTime"])
