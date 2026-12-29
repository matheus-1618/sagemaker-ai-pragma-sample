"""Build a small set of user histories and separate, time-indexed binary outcomes."""
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

NATIVE_EVENTS = {"user_id": "user_id", "ts": "ts", "source": "source", "fields": "fields"}
NATIVE_LABELS = {"user_id": "user_id", "eval_ts": "eval_ts", "label": "label"}


def micros(value):
    """Convert a timestamp to UTC microseconds. Integers already express microseconds."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Found a missing timestamp")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(timezone.utc)
    return int(timestamp.value // 1000)


def read_examples(events_path, labels_path, event_columns, label_columns, field_columns,
                  *, users=64, events_per_user=16, seed=7823):
    """Map local/S3 Parquet columns to serving records. Keep the latest eligible events."""
    if users < 4 or events_per_user < 1:
        raise ValueError("Use at least four users and one event per user")
    events = ds.dataset(str(events_path), format="parquet")
    required = [*event_columns.values(), *field_columns.values()]
    missing = set(required) - set(events.schema.names)
    if missing:
        raise ValueError(f"Missing event columns {sorted(missing)}. Available: {events.schema.names}")
    outcomes, cutoffs = {}, {}
    if labels_path:
        labels = ds.dataset(str(labels_path), format="parquet")
        missing = set(label_columns.values()) - set(labels.schema.names)
        if missing:
            raise ValueError(f"Missing label columns {sorted(missing)}. Available: {labels.schema.names}")
        for row in labels.head(users, columns=list(label_columns.values())).to_pylist():
            identity = row[label_columns["user_id"]]
            label = row[label_columns["label"]]
            if identity is None or identity in outcomes or label not in (0, 1):
                raise ValueError("Provide one distinct, non-null user ID and a binary label per outcome row")
            outcomes[identity] = int(label)
            cutoffs[identity] = micros(row[label_columns["eval_ts"]])
    else:
        for batch in events.to_batches(columns=[event_columns["user_id"]], batch_size=4096):
            for identity in batch.column(0).unique().to_pylist():
                if identity is not None:
                    outcomes[identity] = None
                if len(outcomes) == users:
                    break
            if len(outcomes) == users:
                break
    histories = {key: [] for key in outcomes}
    columns = list(dict.fromkeys([*event_columns.values(), *field_columns.values()]))
    selected = ds.field(event_columns["user_id"]).isin(list(outcomes))
    for batch in events.to_batches(columns=columns, filter=selected, batch_size=4096):
        updates = {}
        for row in batch.to_pylist():
            identity = row[event_columns["user_id"]]
            ts = micros(row[event_columns["ts"]])
            if identity in cutoffs and ts >= cutoffs[identity]:
                continue
            event_source = row[event_columns["source"]]
            if event_source is None:
                raise ValueError("Every request event needs a source")
            raw_fields = (dict(row[event_columns["fields"]] or {}) if "fields" in event_columns
                          else {key: row[value] for key, value in field_columns.items()})
            event = {"ts": ts, "source": str(event_source),
                     "fields": {str(k): str(v) for k, v in raw_fields.items() if v is not None}}
            updates.setdefault(identity, []).append(event)
        for key, group in updates.items():
            histories[key] = sorted(histories[key] + group, key=lambda e: e["ts"])[-events_per_user:]
    ids = [key for key, history in histories.items() if history]
    records = [{"user_id": str(key), "events": histories[key]} for key in ids]
    if not ids:
        raise ValueError("The sample contains no eligible user histories")
    if not labels_path:
        return {"records": records, "labels": [], "calibration": [], "holdout": [], "cutoff_us": []}
    y = np.asarray([outcomes[key] for key in ids])
    rng = np.random.default_rng(seed)
    calibration, holdout = [], []
    for label in (0, 1):
        indices = rng.permutation(np.flatnonzero(y == label)).tolist()
        if len(indices) < 2:
            raise ValueError(f"Need at least two users with label {label} and pre-cutoff events. Increase the sample.")
        n_test = min(len(indices) - 1, max(1, round(len(indices) / 3)))
        holdout.extend(indices[:n_test])
        calibration.extend(indices[n_test:])
    return {"records": records, "labels": y.tolist(), "calibration": sorted(calibration),
            "holdout": sorted(holdout), "cutoff_us": [cutoffs[key] for key in ids]}


def synthetic_examples(*, users=64, events_per_user=16, seed=7823, schema_only=False,
                       event_columns=None, label_columns=None, field_columns=None, parquet_types=None):
    """Generate a new labelled population. Optionally write it using a customer column mapping."""
    from pragmatiq import api

    with TemporaryDirectory(prefix="pragma-eval-") as folder:
        root = Path(folder)
        api.synthesize(out=root, n_users=users, seed=seed, n_workers=0, write_report=False, mule_ring_count=1)
        events, labels = root / "events.parquet", root / "labels" / "ltv_positive.parquet"
        if schema_only:
            # The bounded synthetic files make it practical to illustrate the customer's layout.
            rows = pq.read_table(events).to_pylist()
            for row in rows:
                row["fields"] = dict(row["fields"])
            flat = {column: [row[key] for row in rows] for key, column in event_columns.items() if key != "fields"}
            flat.update({column: [row["fields"].get(key) for row in rows] for key, column in field_columns.items()})
            known_fields = {key for row in rows for key in row["fields"]}
            unknown = set(field_columns) - known_fields
            if unknown:
                raise ValueError(f"Map these fields to generator attributes or supply their synthetic values: {sorted(unknown)}")
            events = root / "customer_events.parquet"
            event_table = pa.table(flat)
            for column, dtype in (parquet_types or {}).items():
                index = event_table.schema.get_field_index(column)
                if index < 0:
                    raise ValueError(f"Type override names an unmapped event column: {column}")
                event_table = event_table.set_column(index, column, event_table.column(column).cast(dtype))
            pq.write_table(event_table, events)
            table = pq.read_table(labels, columns=list(label_columns))
            labels = root / "customer_labels.parquet"
            pq.write_table(table.rename_columns(list(label_columns.values())), labels)
        else:
            event_columns, label_columns, field_columns = NATIVE_EVENTS, NATIVE_LABELS, {}
        sample = read_examples(events, labels, event_columns, label_columns, field_columns,
                               users=users, events_per_user=events_per_user, seed=seed)
    for record in sample["records"]:
        record["user_id"] = f"synthetic-{seed}-{record['user_id']}"
    return sample
