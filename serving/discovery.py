"""Find the Pragma checkpoint produced by one of the two training notebooks."""
import re

from botocore.exceptions import ClientError
from mlflow.exceptions import MlflowException


def discover_model(sm, mlflow_client, registry_name, allowed_machines, path="either", *, run_id="", experiment_name=None):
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
        resources = job["ResourceConfig"]
        machine = resources.get("SelectedInstanceType") or resources.get("InstanceType")
        groups = resources.get("InstanceGroups") or []
        machines = [group["InstanceType"] for group in groups] if groups else [machine]
        if (job["TrainingJobStatus"] == "Completed" and all(t in allowed_machines for t in machines)
                and job.get("ModelArtifacts", {}).get("S3ModelArtifacts")):
            return {"launcher": launcher, "job": job, "training_machine": " + ".join(machines),
                    "training_machines": machines, "model_uri": None, "run_id": None}

    def from_run(run):
        if run.info.status != "FINISHED" or run.data.tags.get("framework") == "pytorch-native":
            return None
        keys = sorted((k for k in run.data.tags if re.fullmatch(r"sagemaker_job\.\d+", k)),
                      key=lambda k: int(k.split(".")[-1]), reverse=True)
        for key in keys:
            found = describe(run.data.tags[key])
            if found:
                return found
        return None

    try:
        versions = mlflow_client.search_model_versions(f"name = '{registry_name}'")
    except MlflowException as error:
        print("Registry lookup:", error.error_code, "| checking training jobs")
        versions = []
    by_run = {}
    for version in sorted(versions, key=lambda v: int(v.version), reverse=True):
        if version.run_id:
            by_run.setdefault(version.run_id, f"models:/{registry_name}/{version.version}")

    def resolve(run):
        found = from_run(run)
        if found:
            identity = run.info.run_id
            return {**found, "run_id": identity, "model_uri": by_run.get(identity)}
        return None

    if run_id:
        found = from_run(mlflow_client.get_run(run_id))
        if not found:
            raise ValueError("Choose a finished Pragma run from 01 or 02 with a matching SageMaker job tag.")
        return {**found, "run_id": run_id, "model_uri": by_run.get(run_id)}

    if experiment_name:
        experiment = mlflow_client.get_experiment_by_name(experiment_name)
        if experiment:
            page_token = None
            while True:
                runs = mlflow_client.search_runs(
                    [experiment.experiment_id], filter_string="attributes.status = 'FINISHED'",
                    order_by=["start_time DESC"], max_results=100, page_token=page_token)
                for run in runs:
                    found = resolve(run)
                    if found:
                        history = mlflow_client.get_metric_history(run.info.run_id, "train/loss")
                        if len({point.step for point in history}) >= 2:
                            return found
                page_token = runs.token
                if not page_token:
                    break

    for identity in by_run:
        try:
            run = mlflow_client.get_run(identity)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            continue
        found = from_run(run)
        if found:
            return {**found, "model_uri": by_run[identity], "run_id": identity}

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
