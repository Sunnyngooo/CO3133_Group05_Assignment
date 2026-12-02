"""Run provenance and compact source snapshots for uncommitted local work."""

from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import zipfile

from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.paths import ROOT


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def timestamp():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def make_run_name(model, seed, smoke=False):
    suffix=datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S")
    return f"{'smoke_' if smoke else ''}{model}_seed{seed}_{suffix}"


def provenance(config, run_dir):
    prepared=config["prepared_data"]
    archive=Path(run_dir)/"source.zip"
    paths=list((ROOT/"assignment3").rglob("*.py"))
    paths += list((ROOT/"configs").glob("assignment3*.yaml"))
    paths += list((ROOT/"assignment3").glob("requirements*.txt"))
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(paths):
            stream.write(path,path.relative_to(ROOT).as_posix())
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip())
    return {"git_commit":commit,"git_dirty":dirty,"source_zip_sha256":file_digest(archive),
            "manifest_sha256":{name:file_digest(resolve_path(prepared[f"{name}_manifest"]))
                               for name in ("train","validation","test")},
            "label_mapping_sha256":file_digest(resolve_path(prepared["label_mapping"])),
            "packages":{name:importlib.metadata.version(name)
                        for name in ("torch","torchvision","transformers","numpy","scikit-learn")},
            "encoder_execution":"online; no feature cache read",
            "approval_basis":"user requested proceeding under assumed proposal approval"}


def validate_provenance(config):
    prepared=config["prepared_data"]
    saved=config["provenance"]
    for name,expected in saved["manifest_sha256"].items():
        if file_digest(resolve_path(prepared[f"{name}_manifest"]))!=expected:
            raise ValueError(f"Manifest changed since training: {name}")
    if file_digest(resolve_path(prepared["label_mapping"]))!=saved["label_mapping_sha256"]:
        raise ValueError("Label mapping changed since training")
