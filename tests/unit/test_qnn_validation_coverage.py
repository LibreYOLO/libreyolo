"""Every validated QNN support claim must be backed by an e2e parity test.

``libreyolo/export/support.py`` is the public promise. This guard statically
reads ``tests/e2e/test_qnn.py`` (no QNN runtime needed) and fails when a
``validated`` QNN row claims a precision or HTP generation that no parity test
exercises, so a claim can never land ahead of its evidence.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_E2E = Path(__file__).resolve().parents[1] / "e2e" / "test_qnn.py"

# list name -> (tasks, precision, index of the target arg or None for FP16 at 79)
_LISTS = {
    "_FP16_DETECTORS": (("detect",), "fp16", None),
    "_W8A8_DETECTORS": (("detect",), "w8a8", 3),
    "_W8A16_DETECTORS": (("detect",), "w8a16", 3),
    "_FP16_SEG_MODELS": (("segment",), "fp16", None),
    "_W8A16_SEG_MODELS": (("segment",), "w8a16", 3),
    "_FP16_POSE_MODELS": (("pose",), "fp16", None),
    "_W8A16_POSE_MODELS": (("pose",), "w8a16", 3),
    "_FP16_OBB_MODELS": (("obb",), "fp16", None),
    "_W8A16_OBB_MODELS": (("obb",), "w8a16", 3),
    "_FP16_CLASSIFY_MODELS": (("classify",), "fp16", None),
    "_W8A16_CLASSIFY_MODELS": (("classify",), "w8a16", 3),
    "_FP16_ZERO_SHOT_MODELS": (("classify", "embed"), "fp16", None),
    "_W8A16_ZERO_SHOT_MODELS": (("classify", "embed"), "w8a16", 3),
    "_FP16_SEMANTIC_MODELS": (("semantic",), "fp16", None),
    "_W8A16_SEMANTIC_MODELS": (("semantic",), "w8a16", 3),
    "_FP16_DEPTH_MODELS": (("depth",), "fp16", None),
    "_W8A16_DEPTH_MODELS": (("depth",), "w8a16", 3),
    "_FP16_RESTORE_MODELS": (("restore",), "fp16", None),
    "_W8A16_RESTORE_MODELS": (("restore",), "w8a16", 3),
}
# Lists whose second positional arg is the task.
_TASKED_LISTS = {
    "_FP16_RAW_OUTPUT_MODELS": ("fp16", None),
    "_W8A16_RAW_OUTPUT_MODELS": ("w8a16", 5),
    "_W8A16_DENSE_MODELS": ("w8a16", 3),
}
_V68_TARGETS = {"68", "qcs6490", "sm8350", "888", "v68"}


def _param_args(node: ast.AST) -> list | None:
    if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "param"):
        return None
    try:
        return [ast.literal_eval(a) for a in node.args]
    except ValueError:
        return None


def _coverage() -> dict[tuple[str, str], set[tuple[str, str]]]:
    tree = ast.parse(_E2E.read_text(encoding="utf-8"))
    cov: dict[tuple[str, str], set[tuple[str, str]]] = {}

    def add(fam: str, task: str, prec: str, target: str) -> None:
        cov.setdefault((fam, task), set()).add((prec, str(target)))

    for stmt in tree.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        name = getattr(stmt.targets[0], "id", None)
        if name == "_QNN_COMBINED_COVERAGE":
            for key, pairs in ast.literal_eval(stmt.value).items():
                for prec, target in pairs:
                    add(key[0], key[1], prec, target)
        elif name in _LISTS and isinstance(stmt.value, ast.List):
            tasks, prec, tidx = _LISTS[name]
            for elt in stmt.value.elts:
                args = _param_args(elt)
                if args:
                    target = "79" if tidx is None else args[tidx]
                    for task in tasks:
                        add(args[0], task, prec, target)
        elif name in _TASKED_LISTS and isinstance(stmt.value, ast.List):
            prec, tidx = _TASKED_LISTS[name]
            for elt in stmt.value.elts:
                args = _param_args(elt)
                if args:
                    add(args[0], args[1], prec, "79" if tidx is None else args[tidx])
    return cov


def _required(constraint: str) -> set[str]:
    """Evidence a constraint string promises: fp16, w8a16@v69+, w8a16@v68."""
    need = set()
    if "FP16" in constraint:
        need.add("fp16")
    if "W8A16" in constraint:
        need.add("w8a16_v69")
        if "HTP v68+" in constraint:
            need.add("w8a16_v68")
    return need


def _have(pairs: set[tuple[str, str]]) -> set[str]:
    have = set()
    for prec, target in pairs:
        if prec == "fp16":
            have.add("fp16")
        elif prec in {"w8a8", "w8a16"}:
            generation = "v68" if target in _V68_TARGETS else "v69"
            have.add(f"{prec}_{generation}")
    return have


def _validated_qnn_rows():
    from libreyolo.export.support import SUPPORT

    return {
        (family, task): entry
        for (family, task, fmt), entry in SUPPORT.items()
        if fmt == "qnn" and entry.tier == "validated"
    }


def test_e2e_coverage_parses():
    cov = _coverage()
    assert ("yolo9", "detect") in cov
    assert ("w8a16", "qcs6490") in cov[("yolo9", "detect")]


def test_every_validated_qnn_claim_has_a_parity_test():
    cov = _coverage()
    missing = []
    for (family, task), entry in sorted(_validated_qnn_rows().items()):
        gaps = _required(entry.constraint or "") - _have(cov.get((family, task), set()))
        if gaps:
            missing.append(f"{family}/{task}: {sorted(gaps)}")
    assert not missing, (
        "Validated QNN rows without a matching parity test in tests/e2e/test_qnn.py "
        "(add the e2e case or lower the claim in support.py):\n  " + "\n  ".join(missing)
    )


def test_w8a8_has_independent_parity_cases_for_every_size():
    from libreyolo.export.qnn import QNN_TARGETS
    from libreyolo.export.support import QNN_W8A8_SIZES, qnn_w8a8_sizes

    cases = next(
        stmt.value.elts
        for stmt in ast.parse(_E2E.read_text(encoding="utf-8")).body
        if isinstance(stmt, ast.Assign)
        and getattr(stmt.targets[0], "id", None) == "_W8A8_DETECTORS"
    )
    covered = {
        (family, size, target)
        for family, size, _, target in map(_param_args, cases)
    }
    advertised = {
        (family, size, target)
        for family in QNN_W8A8_SIZES
        for target in ("79", "qcs6490")
        for size in qnn_w8a8_sizes(family, "detect", QNN_TARGETS[target])
    }
    assert covered == advertised
    assert "w8a16_v68" not in _have({("w8a8", "68")})
