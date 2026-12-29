"""Package the exported Pragma checkpoint, tokenizer and SageMaker inference hooks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
from urllib.parse import urlsplit


def package_model(s3, training_artifact, destination):
    source = urlsplit(training_artifact)
    target = urlsplit(destination)
    with TemporaryDirectory(prefix="pragma-serving-") as workspace:
        folder = Path(workspace)
        s3.download_file(source.netloc, source.path.lstrip("/"), str(folder / "training.tar.gz"))
        with tarfile.open(folder / "training.tar.gz", "r:gz") as original, tarfile.open(folder / "model.tar.gz", "w:gz") as output:
            copied = set()
            for member in original:
                name = member.name.removeprefix("./")
                if not member.isfile() or not name.startswith("run_dir/") or ".." in Path(name).parts:
                    continue
                output.addfile(member, original.extractfile(member))
                copied.add(name)
            if "run_dir/checkpoints/last.pt" not in copied:
                raise ValueError("Select a completed Pragma training artifact with run_dir/checkpoints/last.pt")
            for name in ("inference.py", "requirements.txt"):
                output.add(Path(__file__).with_name(name), arcname="code/" + name)
        s3.upload_file(str(folder / "model.tar.gz"), target.netloc, target.path.lstrip("/"))
    return destination


def package_registered_model(s3, model_uri, destination):
    """Package the run_dir stored inside this exact MLflow model version."""
    import mlflow

    target = urlsplit(destination)
    with TemporaryDirectory(prefix="pragma-registry-") as workspace:
        root = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=workspace))
        flavor = mlflow.models.Model.load(str(root)).flavors["python_function"]
        run_dir = root / flavor["artifacts"]["run_dir"]["path"]
        if not (run_dir / "checkpoints" / "last.pt").is_file():
            raise ValueError("This version needs to contain a Pragma checkpoint and tokenizer")
        output = Path(workspace) / "serving-model.tar.gz"
        with tarfile.open(output, "w:gz") as archive:
            archive.add(run_dir, arcname="run_dir")
            for name in ("inference.py", "requirements.txt"):
                archive.add(Path(__file__).with_name(name), arcname="code/" + name)
        s3.upload_file(str(output), target.netloc, target.path.lstrip("/"))
    return destination
