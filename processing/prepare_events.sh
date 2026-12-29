#!/usr/bin/env bash
set -euo pipefail
python -m pip install --quiet "pragmatiq==1.1.0" "tokenizers>=0.15,<1"
python - "$@" <<'PY'
from pathlib import Path
import sys

import pyarrow.compute as pc
import pyarrow.parquet as pq
from pragmatiq import api

source = sys.argv[1]
inputs = Path("/opt/ml/processing/input")
output = Path("/opt/ml/processing/output")
clean = output / "clean"
clean.mkdir(parents=True, exist_ok=True)

events = pq.read_table(inputs / "events.parquet")
selected = events.filter(pc.equal(events["source"], source))
if selected.num_rows == 0:
    raise ValueError(f"No events have source={source!r}")
profiles = pq.read_table(inputs / "profiles.parquet")
users = pc.unique(selected["user_id"])
profiles = profiles.filter(pc.is_in(profiles["user_id"], value_set=users))
pq.write_table(selected, clean / "events.parquet")
pq.write_table(profiles, clean / "profiles.parquet")

report = api.validate(data_dir=clean)
if not report["ok"]:
    raise ValueError(report["errors"])
shards = api.tokenize(data_dir=clean, out=output / "tokenized", n_workers=0)
print(f"{events.num_rows} input rows -> {selected.num_rows} {source} rows")
print(f"{shards['n_users']} encoded users -> {shards['total_tokens']} tokens")
PY
