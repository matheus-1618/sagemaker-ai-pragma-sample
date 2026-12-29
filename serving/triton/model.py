"""Triton Python backend for the CPU deployment in notebook 03."""
from pathlib import Path
import sys

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        version_dir = Path(__file__).resolve().parent
        sys.path.insert(0, str(version_dir / "packages"))
        from pragmatiq.inference.serve import load

        self.runtime = load(version_dir / "run_dir", device="cpu")

    def execute(self, requests):
        from pragmatiq.inference.serve import decode_request

        responses = []
        for request in requests:
            tensor = pb_utils.get_input_tensor_by_name(request, "records_json")
            records = decode_request(tensor.as_numpy()[0])
            vectors = self.runtime.embed(records)
            output = pb_utils.Tensor("embeddings", vectors)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

    def finalize(self):
        if hasattr(self, "runtime"):
            self.runtime.close()
