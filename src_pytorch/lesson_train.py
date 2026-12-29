"""Train the workshop event encoder on one small batch, on CPU or GPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .train_pt import EventEncoder
else:
    from train_pt import EventEncoder


def train(data_dir, model_dir, steps=2):
    if steps < 1:
        raise ValueError("steps must be at least one")
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "meta.json").read_text())
    sequences = np.load(data_dir / "tokens.npy", mmap_mode="r")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    tokens = torch.tensor(sequences[:4, -8:], dtype=torch.long, device=device)

    # The input is left-padded. Hide the last event and predict its original slots.
    masked = torch.zeros_like(tokens[:, :, 0], dtype=torch.bool)
    masked[:, -1] = tokens[:, -1, 0] != 0
    if not masked.any():
        raise ValueError("The batch needs at least one history ending in an event")
    inputs = tokens.clone()
    inputs[masked] = meta["mask"]
    targets = tokens[masked]
    model = EventEncoder(vocab=meta["vocab"], seq_len=tokens.shape[1],
                         n_slots=tokens.shape[2], d=8, layers=1, heads=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    for _ in range(steps):
        optimizer.zero_grad()
        scores = model(inputs, masked)
        loss = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=0)
        loss.backward()
        optimizer.step()

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "encoder.pt")
    return {"steps": steps, "loss": loss.item(), "device": device, "input_shape": list(tokens.shape)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2)
    options = parser.parse_args()
    result = train(os.environ["SM_CHANNEL_TRAIN"], os.environ["SM_MODEL_DIR"], options.steps)
    print(json.dumps(result))
