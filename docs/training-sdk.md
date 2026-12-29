# SageMaker training parameters

Use this page beside notebooks 01 and 02. The names below come from SageMaker Python SDK **3.33.0**. To inspect the defaults in your own kernel, use the snippets at the end of this page. The SDK can resolve an omitted value such as a role or image from the SageMaker configuration or the current session. [Read the Docs · ModelTrainer](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.train.model_trainer.html#sagemaker.train.model_trainer.ModelTrainer)

## The remote decorator

Each keyword accepted by `@remote` is listed below. The first positional argument, `_func`, is the function Python supplies when applying the decorator. In notebook 01, arguments inside `@remote(...)` describe the job. Arguments in `pretrain(data_uri, run_name, preset, max_steps)` are serialized and delivered to the function inside that job. [GPU example](../01_remote_decorator_gpu.ipynb) · [Read the Docs · decorator arguments](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.core.remote_function.client.html#sagemaker.core.remote_function.client.remote) · [Decorator source at v3.33.0](https://github.com/aws/sagemaker-python-sdk/blob/v3.33.0/sagemaker-core/src/sagemaker/core/remote_function/client.py)

| Job setting | What it controls |
| --- | --- |
| `instance_type`, `instance_count` | Machine type and number of machines. Notebook 01 uses one GPU instance. |
| `image_uri`, `job_conda_env` | Container image and optional Conda environment inside it. Match the Python version of the kernel to the image. |
| `dependencies` | Packages to install in the job. Here it points to `src/requirements-remote.txt`. The SDK also accepts a Conda YAML file or `auto_capture` in a Conda environment. |
| `include_local_workdir`, `custom_file_filter` | Package local modules for import inside the job and choose which files to include. In 01 this makes `src/launch.py` and `pragma_sm/s3io.py` available. |
| `pre_execution_commands`, `pre_execution_script` | Shell commands or a script to run before the function starts. Select one of these options per job. |
| `environment_variables` | Key/value pairs available through `os.environ` in the container. This example passes the MLflow tracking URI and experiment. |
| `sagemaker_session`, `role` | Client session used to submit the job and IAM identity assumed by the training container. |
| `job_name_prefix`, `tags` | Prefix for the SageMaker job name and AWS resource tags. The evidence table searches by prefix. |
| `s3_root_uri`, `s3_kms_key` | S3 staging prefix for the remote function and optional KMS key for its S3 data. The shards have their own URI, passed as a function argument. |
| `volume_size`, `volume_kms_key` | Training storage size in GB and optional KMS key for the attached EBS volume. |
| `subnets`, `security_group_ids`, `encrypt_inter_container_traffic` | VPC placement, network access rules and encryption between training containers. |
| `keep_alive_period_in_seconds` | Seconds to retain provisioned capacity for a matching next job. 01 passes `warm_pool_seconds` to the decorator. The lesson uses 120 seconds for the two-job comparison. Set 0 to release immediately. Retention is billed and zero disables it. |
| `max_runtime_in_seconds`, `max_retry_attempts` | Job time limit and number of retries for SageMaker internal service failures. The application failure in 02 uses a separate relaunch from a checkpoint. |
| `use_spot_instances`, `max_wait_time_in_seconds` | Request managed Spot capacity and set the total time budget, including time waiting for Spot. |
| `use_torchrun`, `use_mpirun`, `nproc_per_node` | Select a distributed launcher and set the number of processes per machine. Notebook 01 runs a single process. |
| `spark_config` | Run the function as a Spark application. The SDK selects a Spark image when this is supplied. |
| `disable_output_compression` | Upload the training job's model artifact to S3 without compression. |

**Try one change.** For a cold-start comparison, set `warm_pool_seconds=0` before defining the decorator. Run both submissions with the same training settings, then compare instance reuse, provisioning time and billable seconds in the receipts. [Settings](../pragma_sm/settings.py) · [How AWS matches warm pools](https://docs.aws.amazon.com/sagemaker/latest/dg/train-warm-pools.html)

## ModelTrainer

Read the configuration in the order a job uses it. The constructor describes the job, configuration objects describe its parts, and `trainer.train(...)` submits it. Notebook 02 shows `trainer.train(...)`, the two-host request, and both checkpoint attempts directly in its cells. Open `launch.main` for the code that runs inside the container. [Notebook 02](../02_modeltrainer_multinode_fault.ipynb) · [Training script](../src/launch.py)

| Constructor fields | What they select |
| --- | --- |
| `training_image`, `training_image_config`, `algorithm_name` | An image and its registry access settings, or a SageMaker algorithm. The sample uses the PyTorch training image. |
| `source_code`, `distributed` | Files, dependencies, entry script and launcher. Here Torchrun starts a process per GPU and each process executes `launch.py`. |
| `compute`, `networking` | Machines, disk, placement and networking. Compare a single machine with multiple GPUs to multiple machines by changing instance type and count. |
| `input_data_config`, `training_input_mode`, `input_s3_key_prefix` | Named data channels, how the container reads them and where the SDK stages local inputs. The sample supplies the train channel at submission. |
| `hyperparameters`, `environment` | Script arguments such as `max_steps`, and environment variables such as `MLFLOW_TRACKING_URI`. See `parse_args` in the entry script for accepted arguments. |
| `checkpoint_config`, `output_data_config` | S3 storage for resumable state and the destination for final output artifacts. |
| `stopping_condition` | Time limits for training, pending capacity and Spot wait. |
| `role`, `sagemaker_session`, `base_job_name`, `tags` | Execution privileges, submitting session, job name prefix and AWS resource tags. |
| `training_mode`, `local_container_root` | Managed job or local container execution, plus the local artifact directory for local mode. |
| `model_package_config`, `config_mgr` | Model package settings for supported recipes and the SDK configuration manager. The sample uses the SDK defaults for both. |

### Configuration objects in the example

| Object | Fields in SDK 3.33.0 | Where to see the effect |
| --- | --- | --- |
| `SourceCode` | `source_dir`, `requirements`, `entry_script`, `command`, `args`, `ignore_patterns` | 02 packages `src/` and executes `launch.py`. 06 packages `src_pytorch/` and executes `train_pt.py`. |
| `Compute` | `instance_type`, `instance_count`, `volume_size_in_gb`, `volume_kms_key_id`, `keep_alive_period_in_seconds`, `instance_groups`, `training_plan_arn`, `instance_placement_config`, `instance_preferences`, `selected_instance_type`, `selected_instance_count`, `enable_managed_spot_training` | Machine count and type appear in the jobs table. The sample uses a 100 GB volume. The SDK also exposes selection fields for configurations with instance preferences. |
| `Torchrun` | `process_count_per_node`, `smp` | Runtime ranks and world size. Doubling the machine count doubles the process count if GPUs per machine stay constant. |
| `InputData` | `channel_name`, `data_source`, `content_type` | Channel `train` maps the S3 prefix to `SM_CHANNEL_TRAIN` in the training container. |
| `CheckpointConfig` | `s3_uri`, `local_path` | Files in the local checkpoint directory (default `/opt/ml/checkpoints`) persist under the S3 prefix and can be restored by another job. |
| `StoppingCondition` | `max_runtime_in_seconds`, `max_wait_time_in_seconds`, `max_pending_time_in_seconds` | The sample gives training four hours and pending capacity at least 1,800 seconds. Managed Spot uses the wait limit. |
| `RetryStrategy` | `maximum_retry_attempts` | `with_retry_strategy(...)` sets the service retry budget. Notebook 02 explicitly launches the recovery job for its injected failure. |

**At submission**, `train(input_data_config=..., wait=True, logs=True)` sends the channels, waits for completion and shows the logs. The other keywords in 3.33.0 are `dry_run` for configuration validation and `on_submit` for a callback once SageMaker accepts the job. Inspect a class or method in Jupyter with `help(Compute)` or `help(ModelTrainer.train)`. Use the examples below to inspect additional settings in the installed SDK. [ModelTrainer source at v3.33.0](https://github.com/aws/sagemaker-python-sdk/blob/v3.33.0/sagemaker-train/src/sagemaker/train/model_trainer.py)

## Check a default in the installed SDK

Run this in a notebook cell. It prints the installed version, the decorator's retention default and the list of job submission arguments. For another default, replace the name inside `parameters[...]`. [Read the Docs · remote](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.core.remote_function.client.html#sagemaker.core.remote_function.client.remote) · [Read the Docs · train](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.train.model_trainer.html#sagemaker.train.model_trainer.ModelTrainer.train)

```python
from importlib.metadata import version
from inspect import signature
from sagemaker.core.remote_function import remote
from sagemaker.train import ModelTrainer

print(version("sagemaker"))
print(signature(remote).parameters["keep_alive_period_in_seconds"].default)
print(signature(ModelTrainer.train))
```

Use `help(remote)` or `help(ModelTrainer)` for complete callable documentation. For a nested setting, go directly to its class. [Compute](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.core.training.configs.html#sagemaker.core.training.configs.Compute) · [CheckpointConfig](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.core.training.configs.html#sagemaker.core.training.configs.CheckpointConfig) · [Torchrun](https://sagemaker.readthedocs.io/en/v3.33.0/api/sagemaker_train.html#sagemaker.train.distributed.Torchrun)
