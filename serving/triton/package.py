"""Build a single-model repository for the SageMaker Triton 25.09 CPU container."""
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


def package_triton_model(s3, serving_uri, destination):
    """Reuse the exact run_dir from the PyTorch serving archive, including its tokenizer."""
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
        raise RuntimeError("Package the Triton 25.09 CPU backend in the workshop's Linux x86_64 Python 3.12 Studio kernel.")
    source, target = urlsplit(serving_uri), urlsplit(destination)
    code_dir = Path(__file__).resolve().parent
    model = "pragmatiq_embedder"
    with TemporaryDirectory(prefix="pragma-triton-") as tmp:
        root = Path(tmp)
        source_archive = root / "source.tar.gz"
        s3.download_file(source.netloc, source.path.lstrip("/"), str(source_archive))
        with tarfile.open(source_archive) as archive:
            files = [m for m in archive if m.isfile() and m.name.removeprefix("./").startswith("run_dir/")]
            archive.extractall(root, members=files, filter="data")
        if not (root / "run_dir/checkpoints/last.pt").is_file():
            raise ValueError("Select the serving archive produced by the packaging cell in notebook 03.")

        # Resolve a CPU-only torch wheel before installing Pragmatiq and its runtime dependencies.
        print("Preparing CPU PyTorch and Pragmatiq for Triton's Python backend...", flush=True)
        pip = [sys.executable, "-m", "pip", "--quiet", "--disable-pip-version-check"]
        subprocess.run([*pip, "download", "--no-deps", "--only-binary=:all:",
                        "--index-url", "https://download.pytorch.org/whl/cpu",
                        "--dest", str(root), "torch==2.8.0+cpu"], check=True)
        wheel, = root.glob("torch-*.whl")
        packages = root / "packages"
        # Triton 25.09 CPU loads NumPy 1.26.4 in its Python worker before importing model.py.
        subprocess.run([*pip, "install", "--no-compile", "--ignore-installed", "--no-warn-conflicts",
                        "--target", str(packages),
                        str(wheel), "pragmatiq==1.1.0", "tokenizers>=0.15,<1",
                        "numpy==1.26.4", "pyarrow==18.1.0"], check=True)

        output = root / "triton.tar.gz"
        with tarfile.open(output, "w:gz", compresslevel=1) as archive:
            archive.add(code_dir / "config.pbtxt", f"{model}/config.pbtxt")
            archive.add(code_dir / "model.py", f"{model}/1/model.py")
            archive.add(root / "run_dir", f"{model}/1/run_dir")
            archive.add(packages, f"{model}/1/packages")
        print(f"Uploading the {output.stat().st_size / (1024 ** 2):.0f} MiB Triton archive...", flush=True)
        s3.upload_file(str(output), target.netloc, target.path.lstrip("/"))
    return destination
