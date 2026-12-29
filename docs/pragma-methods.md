# How Pragma turns events into a model

Start with the [executable CPU walkthrough](../explore_pragmatiq.ipynb). It follows the same purchase from raw Parquet to stored token IDs and retrieves the embedding for its user. The methods below belong to `pragmatiq.api` in Pragma **1.1.0**. Import them with `from pragmatiq import api`.

## Prepare the data

- **Generate sample input with `api.synthesize`.** Pass a destination in `out`, a user count in `n_users` and a `seed` for repeatability. Open `events.parquet` for activity and `profiles.parquet` for user attributes. The returned manifest reports counts. If you have your own Parquet directory, start with validation. [synthesize](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-synthesize)
- **Check the input with `api.validate`.** Pass the directory in `data_dir`. Inspect `ok`, `warnings` and `errors` in the returned report. In an event, `user_id` identifies the customer, `ts` orders their history, `source` identifies the activity and `fields` contains its details. [validate](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-validate) · [Parquet data contract](https://pragmatiq.getdynamiq.ai/docs/reference/data-contract)
- **Encode user histories with `api.tokenize`.** Pass the raw folder in `data_dir` and a new folder in `out`. The tokenizer learns categories, numeric buckets and text pieces. The output folder contains the encoded shards, tokenizer, user index and manifest. Point training at the whole folder. The returned dictionary has counts such as `n_users` and `total_tokens`. [tokenize](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-tokenize)

## Train and read the result

- **Preview the run with `api.pretrain_plan`.** Pass `shard_dir`, `model_size` and the same `config` you intend to train with. Inspect the resolved device, token budget and step limit in the returned dictionary. [pretrain_plan](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-pretrain_plan)
- **Fit the model with `api.pretrain`.** Pass the tokenizer's output folder as `shard_dir`. Give this run a `run_name`, choose a `model_size`, and use `runs_root` for the parent output directory. The return value gives you `steps`, `last_metrics` and `run_dir`. The saved weights are in `run_dir/checkpoints/last.pt`. [pretrain](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-pretrain)
- **Embed users with `api.embed`.** Pass the same `shard_dir`, the trained `run_dir` as `run`, and a Parquet filename in `out`. Read that file for a row per user with an embedding. The return value reports the user count and vector width. [embed](https://pragmatiq.getdynamiq.ai/docs/reference/api#api-embed)

## How the SageMaker sample passes the dataset

In **00**, `upload_dir(local, uri)` copies the raw and tokenized directories to separate S3 prefixes. The last cell prints the tokenized prefix. [Preparation notebook](../00_setup_and_data.ipynb) · [S3 helper source](../pragma_sm/s3io.py)

In **01**, `@remote` runs the decorated Python function on a managed instance. Its argument `data_uri` receives the tokenized prefix. Inside the job, `download_dir(uri, local)` copies those files to `/tmp/data`. The workshop function `train_with_tracking(shard_dir=...)` hands that local path to `api.pretrain`, logs to MLflow and returns the last metrics and run ID. [GPU notebook](../01_remote_decorator_gpu.ipynb) · [Training function](../src/launch.py) · [Read the Docs · @remote](https://sagemaker.readthedocs.io/en/v3.33.0/api/generated/sagemaker.core.remote_function.client.html#sagemaker.core.remote_function.client.remote)

In **02**, `ModelTrainer.train` receives an `InputData` channel called `train` with the same S3 prefix. SageMaker downloads the files, sets `SM_CHANNEL_TRAIN`, and starts `launch.py`. Its `main` reads that path and calls `train_with_tracking`. [Multi-node notebook](../02_modeltrainer_multinode_fault.ipynb) · [SDK v3 parameter guide](training-sdk.md)

## Other public Pragma methods

Choose a method according to what you want to do with the trained model. See its full signature, options and return values in the [Pragma API reference](https://pragmatiq.getdynamiq.ai/docs/reference/api) or the [version 1.1.0 implementation](https://github.com/dynamiq-ai/pragmatiq/blob/v1.1.0/pragmatiq/api.py).

- `probe` fits a prediction head on frozen embeddings using a label table. `finetune` trains adapters and a task head on labels.
- `uplift` evaluates the effect of a campaign using a label table. `gnn` compares anti-money-laundering models using embeddings, transfers and labels.
- `export` writes an ONNX model. `benchmark` measures embedding throughput on a shard directory and writes a Markdown report.
- `runs_list` lists local or stored Pragma runs under a root. `runs_compare` returns final metrics for the run names you supply.
- `calibrate` fits the synthetic generator configuration to aggregate statistics. `quickstart` executes a synthetic-data, tokenization, training and probe example. `info` reports the installed versions, devices and available features.
