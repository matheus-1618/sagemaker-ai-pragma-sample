# Train an event-sequence model on Amazon SageMaker AI

Given a user's transaction history, Pragma learns a vector that describes the sequence. This sample follows synthetic events from a raw row to a trained model and its MLflow history.

## Customer walkthrough

1. [00 · Prepare data](00_setup_and_data.ipynb) — generate or reuse synthetic events, inspect the schema and write tokenized shards to S3.
2. [01 · Train a decorated function](01_remote_decorator_gpu.ipynb) — pass the existing shard URI into a GPU function. Each decorator argument has a default, explanation and example in the notebook.
3. [02 · Train an entry script](02_modeltrainer_multinode_fault.ipynb) — bind the same data to a ModelTrainer channel, check the GPU quota and test checkpoint recovery.
4. [03 · Host and invoke the model](03_hosting.ipynb) — automatically select a model from 01 or 02, invoke a temporary endpoint and compare against a local reference and held-out labels.
5. [04 · Inspect MLflow and the registry](04_mlflow_registry.ipynb) — trace a training run to its metrics, model and version.
6. [05 · Run the two pipelines](05_pipeline.ipynb) — inspect and run the processing, training, registration and hosting steps.
7. [06 · Optional plain PyTorch](06_pytorch_optional.ipynb) — edit a real training file and run it locally or with either managed launcher.

[Pragma API notebook](explore_pragmatiq.ipynb) · [Pragma methods](docs/pragma-methods.md) · [SDK v3 parameter guide](docs/training-sdk.md) · [Cleanup](99_teardown.ipynb)

## Prerequisites

- A region with SageMaker MLflow Apps (for example `us-east-1`, `us-west-2`, `sa-east-1`).
- SageMaker Studio with internet access and a CPU **JupyterLab** space (`ml.m5.large` is enough).

### Quota

| Purpose | Instance | Quota needed |
| ------- | -------- | ------------ |
| Data generation | `ml.m5.4xlarge` | 1 |
| GPU training (default profile) | `ml.g5.2xlarge` | 1 |
| Multi-node (scale profile, optional) | two matching `ml.g5.xlarge`, `ml.g4dn.xlarge` or `ml.g5.2xlarge` hosts | 2 |

Quota is not capacity. A job within quota can still wait in `Pending - waiting for
capacity`; that wait is not billed. Notebook 02 passes eligible types to SageMaker as ordered SDK instance preferences. The service selects the hardware. A two-node comparison pins the actual one-node type.

## Quick start

1. In SageMaker Studio, open a CPU **JupyterLab** space (`ml.m5.large` is enough) and get this folder into it (`git clone` or upload).
2. From a JupyterLab terminal in this folder, create the kernel. `@remote` needs the same Python version in the notebook and in the job image (the PyTorch 2.8 DLC ships Python 3.12):
   ```bash
   bash setup_studio_kernel.sh      # creates the "Python 3.12 (pragma)" kernel (~3-6 minutes)
   ```
3. Open `00_setup_and_data.ipynb` with the **Python 3.12 (pragma)** kernel. If you already have an MLflow App (or tracking server), paste its ARN into the configuration cell (`PRAGMA_MLFLOW_ARN`); otherwise the notebook creates one. Run it to the end: it writes `pragma_config.json`, which the other notebooks read automatically.
4. Run 01 or 02 for GPU training. Open 03 to find and host the trained encoder, then 04 to review its MLflow history and 05 for the end-to-end pipelines. Notebook 06 is optional.
5. When you are done, run `99_teardown.ipynb`.

## Time and cost

For a four-hour class with account access in place, reserve 40 minutes for setup and data (00), 30 for the decorator (01), 40 for ModelTrainer (02), 30 for hosting (03) and 20 for MLflow (04). This leaves 80 minutes for discussion, capacity waits or an optional recovery exercise. The 01 block includes the two-job reuse demonstration. Run only cell A to use one GPU job in 01. Notebook 02 submits one baseline or reopens its matching result. With two-node testing enabled it checks the regional quota before submission. Notebook 03 uses one temporary CPU endpoint. Open 04 in a second kernel during training to see new samples arrive.

| Notebook | What starts a charge |
| --- | --- |
| 00 · Data | Generating a new dataset provisions a CPU job. A fresh account starts with 64 synthetic users by default. An existing shard manifest lets the lesson reuse the data. |
| 01 · Decorator | Each of cells A and B submits one GPU job. Run All submits both. The default retains each GPU for up to 120 seconds, billed separately from training. |
| 02 · ModelTrainer | Run All uses one baseline or reuses its existing result. Two-node scaling and the two recovery attempts are opt-in and bill their selected machines. |
| 03 · Hosting | The live test hosts on CPU or G4dn until cleanup, scores held-out users from a separate 256-user synthetic population and saves its receipt. |
| 04 · MLflow | Queries use the tracking service and underlying storage. Registering a version retains its model artifacts. |
| 05 · Pipelines | Starting a graph runs Processing, training, registration and, by default, a temporary endpoint test. |
| 06 · Optional PyTorch | The local loop uses the Studio kernel. Each managed submission adds a training job. |

Job count, billed seconds, warm-pool retention and instance type determine the bill. The pipelines use CPU for processing, registration and endpoint testing, and a GPU for training. Use 04 to read the loss, throughput and GPU history of the exact run shown to the class.

- **Training jobs** bill only while running. See <https://aws.amazon.com/sagemaker/ai/pricing/>.
  Capacity waits are not billed; a retained warm pool is billed until it expires.
- **SageMaker MLflow App** has no additional charge for the App itself. You pay for the S3
  artifacts and for the resources that log to it; check the pricing page.
- **Studio:** stop the JupyterLab space when you are done, and run `99_teardown.ipynb`.

## Configuration

All settings live in `pragma_sm/settings.py`. Account, bucket and role are derived
from the active credentials, and any value can be overridden with `PRAGMA_<NAME>` in the
configuration cell before importing settings (or in `pragma_config.json`).

| Profile | Instances | How to set it |
| ------- | --------- | ------------- |
| Default | 01 uses 1x `ml.g5.2xlarge`. In 02 the first preference is 1x `ml.g5.xlarge` | nothing to change |
| T4 fallback | 1x `ml.g4dn.xlarge` | Set `gpu_choices = ["ml.g4dn.xlarge"]` in 02. For 06 use `PRAGMA_INSTANCE_CANDIDATES="ml.g4dn.xlarge"`. |
| Matched scale test | 2x the same permitted type | 02 checks the quota for each type before submitting. |

Other variables:

| Variable | Purpose |
| -------- | ------- |
| `PRAGMA_MLFLOW_ARN` | Use an existing MLflow App or tracking server |
| `PRAGMA_ROLE_ARN` | Use a specific role for the jobs |
| `PRAGMA_REGION` | Change the region |
| `model_preset` in 01 and `model_size` in 02 | These notebook variables choose the encoder preset. Both workshop runs use `small` and 300 optimizer steps. A single-G5 reference measured 276 seconds inside the Pragma training wrapper. Job startup adds time. |
| `PRAGMA_MAX_PENDING_S` | Maximum pending-capacity wait for a training job (default and minimum 1800 s) |
| `PRAGMA_LAUNCHER` | Launcher for notebook 06: `modeltrainer` (default) or `remote` |
| `keep_alive_period_in_seconds` in 01 | The decorator reads `warm_pool_seconds` (default 120). Set 0 to release the GPU immediately. Executing cell B always submits its own job. |

### Permissions

| Scenario | Job role |
| -------- | -------- |
| You can create IAM roles | Notebook 00 creates `PragmaSageMakerExecutionRole` |
| No IAM permissions | The Studio execution role (`get_execution_role()`) is used automatically |
| Specific role | `PRAGMA_ROLE_ARN` |

The job role needs:

- `AmazonSageMakerFullAccess`.
- `sagemaker-mlflow:*`, which `AmazonSageMakerFullAccess` does **not** include:
  ```json
  {"Effect": "Allow", "Action": "sagemaker-mlflow:*",
   "Resource": ["arn:aws:sagemaker:<region>:<account>:mlflow-app/*", "arn:aws:sagemaker:<region>:<account>:mlflow-tracking-server/*"]}
  ```
- Optionally `servicequotas:GetServiceQuota`. Without it, notebook 02 uses the configured
  instance list without checking quotas.

## `@remote` vs `ModelTrainer`

Both launch the same Pragma training helper and log to MLflow. For a performance comparison, use the same preset, step limit, data and instance type.

| | `@remote` (notebook 01) | `ModelTrainer` (notebook 02) |
| - | ---------------------- | --------------------------- |
| What it is | A decorator that turns a Python function into a training job | An SDK v3 object that describes the job (compute, data, checkpoints) |
| Best for | Exploring and iterating from a notebook | Multi-node, resume, CI/CD and Pipelines |
| Multi-node | SDK supports distributed launchers such as Torchrun | Native (`instance_count` + `Torchrun`) |
| What comes back | The function's return value, in the notebook | Artifacts in S3 + MLflow |

## MLflow metrics

| Namespace | Contents |
| --------- | -------- |
| `train/*` | Loss, masked-modeling accuracy, `grad_norm`, learning rate |
| `perf/*` | Throughput (tokens or events per second) and time per attempt |
| `system/*` | **System metrics** tab: per-GPU utilization, memory and power, CPU and network |

A job relaunched after a failure continues the same MLflow run, tagged with
`resumed_count` and `sagemaker_job.N`.

## Reference results

Open 01 for the real warm-pool receipts on the G5, 02 for GPU quota and checkpoint recovery, 03 for endpoint requests and the cost tables next to the corresponding operations. A two-node scaling percentage requires two eligible instances of a single type.

## Layout

```
├── 00_setup_and_data.ipynb … 99_teardown.ipynb   notebooks (run in order, starting at 00)
├── requirements.txt          notebook kernel dependencies
├── setup_studio_kernel.sh    creates the Python 3.12 kernel
├── pragma_sm/                runs in the notebook: config, resource setup/teardown, instance selection by quota, evidence tables
├── src/                      runs in the jobs: pragmatiq entrypoint (launch.py), MLflow bridge, job requirements
└── src_pytorch/              runs in the jobs: plain PyTorch version (prep_pt.py, train_pt.py)
```

## Troubleshooting

| Symptom | What to do |
| ------- | ---------- |
| `Pending - waiting for capacity` | Expected and not billed. After `PRAGMA_MAX_PENDING_S` the next instance type in the list is tried |
| `ResourceLimitExceeded` | Missing quota for the instance type. Request an increase in Service Quotas or change `PRAGMA_INSTANCE_CANDIDATES` |
| `shard directory ... does not exist` | Notebook 00 has not finished. Wait for the `pragma-dataprep` job to reach `Completed` |
| `403` / `AccessDenied` from MLflow | The job role needs `sagemaker-mlflow:*` on the MLflow ARN |
| Model missing from the SageMaker Model Registry | The MLflow App needs `ModelRegistrationMode=AutoModelRegistrationEnabled` (notebook 00 enables it) |

## Technical details

- **Checkpoints:** training writes to `/opt/ml/checkpoints`, which SageMaker syncs to S3. A
  job relaunched with the same `checkpoint_s3_uri` resumes from the latest checkpoint, but
  requires the same world size.
- **Injected failure:** `--fail_at_step N` kills rank 0 after a checkpoint at step >= N. A
  marker is written to S3 so the relaunched job does not fail again.
- **SDK v3 inside `@remote`:** the PyTorch DLC ships SDK v2, so `sagemaker>=3.33` is in the
  `@remote` job dependencies.
- **`tokenizers` < 1.0:** pragmatiq 1.1.0 does not pin it, and `tokenizers` 1.0 removed
  `tokenizers.trainers`.
- **MLflow:** the client library is pinned to 3.16, matching the MLflow App version.

## References

- [Remote function implementation in SageMaker SDK v3.33.0](https://github.com/aws/sagemaker-python-sdk/blob/v3.33.0/sagemaker-core/src/sagemaker/core/remote_function/client.py)
- [`pragmatiq`](https://github.com/dynamiq-ai/pragmatiq)
- [Amazon SageMaker AI pricing](https://aws.amazon.com/sagemaker/ai/pricing/)
