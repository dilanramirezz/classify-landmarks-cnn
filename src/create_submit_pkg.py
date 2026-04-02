import datetime
import subprocess
import sys
import tarfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOTEBOOKS = [
    "cnn_from_scratch.ipynb",
    "transfer_learning.ipynb",
    "app.ipynb",
]

ROOT_FILES = [
    "README.md",
    "PROF_REVIEW.md",
    "ENTREGA_FINAL.md",
    "requirements.txt",
    "mean_and_std.pt",
]

CHECKPOINTS = [
    "checkpoints/original_exported.pt",
    "checkpoints/transfer_exported.pt",
]

STATIC_DIRS = [
    "static_images",
]


def export_notebooks_to_html():
    for notebook_name in NOTEBOOKS:
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            notebook_name,
        ]

        print(f"executing: {' '.join(cmd)}")
        subprocess.check_call(cmd, cwd=PROJECT_ROOT)


def iter_submission_files():
    for file_name in ROOT_FILES + NOTEBOOKS:
        path = PROJECT_ROOT / file_name
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
        yield path

    for notebook_name in NOTEBOOKS:
        html_path = (PROJECT_ROOT / notebook_name).with_suffix(".html")
        if not html_path.exists():
            raise FileNotFoundError(f"Expected HTML export not found: {html_path}")
        yield html_path

    src_dir = PROJECT_ROOT / "src"
    for path in sorted(src_dir.glob("*.py")):
        yield path

    for checkpoint_name in CHECKPOINTS:
        path = PROJECT_ROOT / checkpoint_name
        if not path.exists():
            raise FileNotFoundError(f"Required checkpoint not found: {path}")
        yield path

    for static_dir_name in STATIC_DIRS:
        static_dir = PROJECT_ROOT / static_dir_name
        for path in sorted(static_dir.rglob("*")):
            if path.is_file() and ":Zone.Identifier" not in path.name:
                yield path


def create_submit_pkg():
    export_notebooks_to_html()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%Hh%Mm")
    package_root = Path(f"classify_landmarks_submission_{timestamp}")
    outfile = PROJECT_ROOT / f"submission_professor_{timestamp}.tar.gz"

    print(f"Adding files to {outfile.name}")
    with tarfile.open(outfile, "w:gz") as tar:
        for path in iter_submission_files():
            arcname = package_root / path.relative_to(PROJECT_ROOT)
            print(arcname)
            tar.add(path, arcname=str(arcname))

    print("")
    msg = f"Done. Please submit the file {outfile.name}"
    print("-" * len(msg))
    print(msg)
    print("-" * len(msg))


if __name__ == "__main__":
    create_submit_pkg()
