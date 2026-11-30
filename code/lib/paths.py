"""Resolve code, generated files and external inputs without using the launch directory."""
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys

LIB = Path(__file__).resolve().parent
CODE = LIB.parent

def directory(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()

SOURCE = directory("EA_SOURCE", CODE.parent / "local" / "source")
WORK = directory("EA_WORK", CODE.parent / "local" / "work")
ARTIFACTS = directory("EA_ARTIFACTS", CODE.parent / "local" / "artifacts")
UPSTREAM = directory("EA_UPSTREAM", CODE.parent / "local" / "upstream")
REFERENCES = directory("EA_REFERENCES", SOURCE / "release_inputs.json")

def stage(name):
    return directory("EA_STAGE_" + name.upper(), ARTIFACTS / name)

def input_stage(artifact_root, name):
    """Resolve a stage inside an explicit artifact root, honoring overrides on the default root."""
    return stage(name) if artifact_root.resolve() == ARTIFACTS else artifact_root / name

def archived_source_path(recorded, expected_parent):
    """Translate an absolute path in a historical receipt to its current archive root."""
    parts = PurePosixPath(recorded.replace(chr(92), "/")).parts
    depth = len(expected_parent.relative_to(SOURCE).parts) + 1
    return SOURCE.joinpath(*parts[-depth:])

def load_frozen_scope(source_root, prior_stage):
    """Load the original external module and locate the separate source used to verify it."""
    implementation = directory("EA_FROZEN_SCOPE_IMPL", source_root / "query_scope.py")
    reference_file = directory("EA_FROZEN_SCOPE_REFERENCE", prior_stage / "source_reference/query_scope.py")
    spec = importlib.util.spec_from_file_location("frozen_scope_reference", implementation)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, reference_file

def protocol(name):
    return directory("EA_PROTOCOLS", LIB / "protocols") / name

def reference(name):
    with REFERENCES.open(encoding="utf-8") as stream:
        return json.load(stream)[name]

# Only the explicitly imported cross-stage helpers are on this search path.
# Keep the entry script's own directory first (some stages have a scope.py).
for folder in (LIB, CODE / "dp_local", CODE / "label_ladder", CODE / "strong",
               CODE / "tables", CODE / "catalog", WORK / "ports"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
