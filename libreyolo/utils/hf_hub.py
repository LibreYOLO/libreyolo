"""Hugging Face Hub integration: load checkpoints from any repo, push your own.

Two directions, both optional (``pip install "libreyolo[hf]"``):

- Loading: ``LibreYOLO("owner/repo")`` or ``LibreYOLO("hf://owner/repo")``
  downloads a LibreYOLO checkpoint from any Hub repository into the shared
  huggingface_hub cache and loads it through the normal metadata-validated
  path. ``hf://owner/repo@revision/file.pt`` pins a revision and file.
- Pushing: :func:`push_model_to_hub` / :func:`push_checkpoint_to_hub` upload a
  schema v1.0 checkpoint as ``model.pt`` plus an auto-generated model card
  derived from the checkpoint metadata.

``huggingface_hub`` is imported lazily so ``import libreyolo`` never pays for
it and torch-free deployments are unaffected.
"""

from __future__ import annotations

import logging
import os
import re
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("libreyolo")

HF_URI_PREFIX = "hf://"

# =============================================================================
# Endpoint (HF_ENDPOINT) handling
# =============================================================================

#: The public Hub. Hardcoded weight and dataset URLs use this canonical form;
#: :func:`apply_hf_endpoint` points them at ``HF_ENDPOINT`` at download time.
HF_DEFAULT_ENDPOINT = "https://huggingface.co"

#: Community-run Hub mirror suggested to users who cannot reach huggingface.co.
HF_COMMUNITY_MIRROR = "https://hf-mirror.com"


def hf_endpoint_is_set() -> bool:
    """True when the user set ``HF_ENDPOINT`` to a non-empty value."""
    return bool(os.environ.get("HF_ENDPOINT", "").strip())


def hf_base_url() -> str:
    """Base URL of the Hugging Face Hub, honouring ``HF_ENDPOINT``.

    Same rule as ``huggingface_hub``: the variable wins when set, and a
    trailing slash is stripped. Read on every call, so setting the variable
    after ``import libreyolo`` still takes effect for direct URL downloads.
    """
    endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    return (endpoint or HF_DEFAULT_ENDPOINT).rstrip("/")


def hf_url(path: str) -> str:
    """Build a Hub URL, e.g. ``hf_url("LibreYOLO/x/resolve/main/x.pt")``."""
    return f"{hf_base_url()}/{path.lstrip('/')}"


def apply_hf_endpoint(url: str) -> str:
    """Point a canonical ``https://huggingface.co/...`` URL at ``HF_ENDPOINT``.

    Any other URL (another host, or one already on the endpoint) is returned
    unchanged.
    """
    prefix = HF_DEFAULT_ENDPOINT + "/"
    if isinstance(url, str) and url.startswith(prefix):
        return hf_url(url[len(prefix) :])
    return url


def canonical_hf_url(url: str) -> str:
    """Inverse of :func:`apply_hf_endpoint`: map an endpoint URL back to
    ``https://huggingface.co/...`` so it can be compared with pinned URLs."""
    base = hf_base_url() + "/"
    if (
        isinstance(url, str)
        and base != HF_DEFAULT_ENDPOINT + "/"
        and url.startswith(base)
    ):
        return f"{HF_DEFAULT_ENDPOINT}/{url[len(base):]}"
    return url


def _is_connection_failure(exc: BaseException | None) -> bool:
    """True if ``exc`` or anything in its cause chain is a network failure
    (cannot connect, DNS failure, connection reset, timeout).

    An HTTP status error (401, 404, 500, ...) means the server answered, so a
    mirror would not help: it is checked first and stops the walk.
    """
    from urllib.error import HTTPError, URLError

    network_types: list[type] = [
        ConnectionError,
        TimeoutError,
        socket.timeout,
        URLError,
    ]
    status_types: list[type] = [HTTPError]
    try:
        import requests

        network_types += [
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ]
        status_types.append(requests.exceptions.HTTPError)
    except ImportError:  # pragma: no cover - requests is a core dependency
        pass
    try:  # huggingface_hub 1.x talks to the Hub through httpx
        import httpx

        network_types += [
            httpx.NetworkError,  # ConnectError, ReadError, WriteError, ...
            httpx.TimeoutException,  # ConnectTimeout, ReadTimeout, ...
            httpx.ProxyError,
        ]
        status_types.append(httpx.HTTPStatusError)
    except ImportError:
        pass
    network, status = tuple(network_types), tuple(status_types)
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, status):
            return False
        if isinstance(exc, network):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def hf_unreachable_hint(exc: BaseException | None, url: str | None = None) -> str:
    """Advice to append to a failed Hub download, or ``""`` when it does not fit.

    Only given when the failure is a connection error or timeout, the target
    is huggingface.co (``url=None`` means a Hub call), and ``HF_ENDPOINT`` is
    not set. LibreYOLO never switches to a mirror on its own.
    """
    if hf_endpoint_is_set() or not _is_connection_failure(exc):
        return ""
    if url is not None:
        host = urlparse(url).netloc.lower()
        if host != "huggingface.co" and not host.endswith(".huggingface.co"):
            return ""
    return (
        "\nhuggingface.co may be unreachable from your network (it is "
        "blocked in mainland China, for example). To download through a "
        "Hugging Face mirror, set HF_ENDPOINT and retry:\n"
        f"  export HF_ENDPOINT={HF_COMMUNITY_MIRROR}\n"
        "hf-mirror.com is a community mirror, not run by Hugging Face or "
        "LibreYOLO. You can also download the weights manually and pass the "
        "local file path instead."
    )

# The canonical checkpoint filename inside a pushed repo. Loading does not
# depend on it (any single .pt in a repo is picked up), but a fixed name keeps
# repeated pushes to the same repo as updates rather than accumulating files.
HUB_CHECKPOINT_FILENAME = "model.pt"

_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# A bare ``owner/name`` string whose last segment has a file extension keeps
# its historical meaning: a (possibly missing) local path that the legacy
# auto-download flow may create (``weights/model.pt``, ``ckpts/best.pth.tar``,
# ``cfg/yolov4.weights``). A dot followed by a digit is a version
# (``owner/model-v1.5``), not an extension, so such repo ids stay on the Hub.
_FILE_EXTENSION_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]*$")

# Names the factory routes by name and auto-downloads itself, with or without
# an extension (``models/librefacerec-l``).
_LOCAL_NAME_PREFIXES = ("librefacerec-",)


def _names_local_artifact(model_path: str) -> bool:
    name = model_path.rsplit("/", 1)[-1].lower()
    return bool(_FILE_EXTENSION_RE.search(name)) or name.startswith(
        _LOCAL_NAME_PREFIXES
    )


# File types inside a Hub repo that LibreYOLO(...) can load directly.
_WEIGHT_CANDIDATE_SUFFIXES = (".pt", ".safetensors")

# Canonical LibreYOLO task -> Hub pipeline_tag. Tasks without a good Hub
# equivalent are simply omitted from the card front matter.
_PIPELINE_TAGS = {
    "detect": "object-detection",
    "obb": "object-detection",
    "point": "object-detection",
    "segment": "image-segmentation",
    "semantic": "image-segmentation",
    "panoptic": "image-segmentation",
    "pose": "keypoint-detection",
    "classify": "image-classification",
    "depth": "depth-estimation",
    "edge": "image-to-image",
    "normal": "image-to-image",
    "restore": "image-to-image",
    "matte": "image-to-image",
    "ocr": "image-to-text",
    "embed": "image-feature-extraction",
}


@dataclass(frozen=True)
class HubRef:
    """A parsed Hugging Face Hub model reference."""

    repo_id: str
    filename: str | None = None
    revision: str | None = None


def _require_hub():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "This model reference points to the Hugging Face Hub, which "
            "requires the optional huggingface_hub package. Install it with: "
            'pip install "libreyolo[hf]"'
        ) from exc
    return huggingface_hub


def _is_valid_repo_id(repo_id: str) -> bool:
    parts = repo_id.split("/")
    return len(parts) == 2 and all(_REPO_SEGMENT_RE.match(part) for part in parts)


def parse_hub_reference(model_path: str) -> HubRef | None:
    """Parse a model path into a :class:`HubRef`, or None for local paths.

    Recognized forms:

    - ``hf://owner/repo`` (optionally ``@revision``, optionally a trailing
      ``/path/to/file`` inside the repo)
    - bare ``owner/repo`` when it cannot be a local path: exactly one forward
      slash, valid Hub characters, no file extension, not a LibreYOLO
      auto-download name, and nothing with that name on disk.
    """
    if not isinstance(model_path, str) or not model_path:
        return None

    if model_path.startswith(HF_URI_PREFIX):
        remainder = model_path[len(HF_URI_PREFIX) :].strip("/")
        parts = remainder.split("/")
        if len(parts) < 2:
            raise ValueError(
                f"Invalid Hugging Face reference {model_path!r}. Expected "
                "hf://owner/repo, hf://owner/repo@revision, or "
                "hf://owner/repo/path/to/file.pt."
            )
        owner, name = parts[0], parts[1]
        revision = None
        if "@" in name:
            name, _, revision = name.partition("@")
            if not revision:
                raise ValueError(
                    f"Invalid Hugging Face reference {model_path!r}: empty "
                    "revision after '@'."
                )
        repo_id = f"{owner}/{name}"
        if not _is_valid_repo_id(repo_id):
            raise ValueError(
                f"Invalid Hugging Face repository id {repo_id!r} in "
                f"{model_path!r}."
            )
        filename = "/".join(parts[2:]) or None
        return HubRef(repo_id=repo_id, filename=filename, revision=revision)

    # Bare owner/repo form: conservative, never claims anything that could be
    # (or become) a local path.
    if "\\" in model_path or model_path.count("/") != 1:
        return None
    if model_path.startswith((".", "~", "/")) or ":" in model_path:
        return None
    if _names_local_artifact(model_path):
        return None
    if not _is_valid_repo_id(model_path):
        return None
    if Path(model_path).exists() or _owner_dir_exists(model_path.split("/")[0]):
        return None
    return HubRef(repo_id=model_path)


def _owner_dir_exists(owner: str) -> bool:
    """Whether a folder named exactly ``owner`` is in the working directory.

    Case-sensitive on purpose: on macOS and Windows ``Path("LibreYOLO")``
    also matches a ``libreyolo/`` clone, which would shadow every
    ``LibreYOLO/<repo>`` Hub id.
    """
    try:
        return owner in os.listdir(".") and Path(owner).is_dir()
    except OSError:
        return False


def looks_like_repo_id(model_path: str) -> bool:
    """Pure-syntax check: could this string name a Hub repo (``owner/name``)?

    Unlike :func:`parse_hub_reference` this never consults the filesystem, so
    it can explain a failed local load that shadowed a plausible Hub id.
    """
    return (
        isinstance(model_path, str)
        and model_path.count("/") == 1
        and "\\" not in model_path
        and ":" not in model_path
        and not _names_local_artifact(model_path)
        and _is_valid_repo_id(model_path)
    )


def _auth_help(repo_id: str, *, write: bool = False) -> str:
    lines = [
        "Authenticate with the Hugging Face Hub in one of these ways:",
        "  1. Run `hf auth login` once (stores a token on this machine).",
        "  2. Set the HF_TOKEN environment variable to a token.",
        "  3. Pass token='hf_...' to this call.",
        "Create tokens at https://huggingface.co/settings/tokens.",
    ]
    if write:
        lines.append(
            f"Pushing to '{repo_id}' needs a token with WRITE scope "
            "(fine-grained tokens must include this repository)."
        )
    return "\n".join(lines)


def _select_repo_weight_file(repo_files: list[str], repo_id: str) -> str:
    candidates = [
        f for f in repo_files if f.lower().endswith(_WEIGHT_CANDIDATE_SUFFIXES)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No loadable checkpoint (*.pt or *.safetensors) found in Hugging "
            f"Face repo '{repo_id}'. Files present: {sorted(repo_files)}"
        )
    if len(candidates) == 1:
        return candidates[0]
    pt_files = [f for f in candidates if f.lower().endswith(".pt")]
    if len(pt_files) == 1:
        return pt_files[0]
    # Several checkpoints: prefer the one named after the repo, the LibreYOLO
    # convention (LibreYOLO/LibreYOLO9t -> LibreYOLO9t.pt). Exact case first,
    # then a case-insensitive match if it is unique.
    repo_name = repo_id.rsplit("/", 1)[-1]
    pool = pt_files or candidates
    for same in (
        lambda stem: stem == repo_name,
        lambda stem: stem.casefold() == repo_name.casefold(),
    ):
        named = [f for f in pool if same(Path(f).stem)]
        if len(named) == 1:
            return named[0]
    candidates = sorted(candidates)
    raise ValueError(
        f"Hugging Face repo '{repo_id}' contains multiple checkpoints: "
        f"{candidates}. Select one explicitly with "
        f"LibreYOLO('hf://{repo_id}/<filename>'), for example:\n"
        f"    model = LibreYOLO('hf://{repo_id}/{candidates[0]}')"
    )


# =============================================================================
# LibreYOLO org repos that LibreYOLO() does not load
# =============================================================================
#
# Some repos in the LibreYOLO Hugging Face org hold models that load through
# another entry point (LibreVLM, LibreGen, LibreSAM, ...), components that a
# pipeline downloads by itself, or weights of a family this version does not
# include. LibreYOLO("LibreYOLO/<repo>") would otherwise download gigabytes and
# then fail with "no LibreYOLO checkpoint" or "multiple checkpoints", so these
# repos are recognized up front, before any network call, and the error names
# the call that works. Keyed by repo name (case-insensitive) under the
# LibreYOLO owner only; repos of other owners are never matched.


@dataclass(frozen=True)
class HubRepoUsage:
    """How to use a LibreYOLO org repo that ``LibreYOLO()`` does not load.

    ``imports`` lists the ``(module, name)`` pairs the ``code`` snippet needs;
    a unit test checks that every one of them exists.
    """

    summary: str
    imports: tuple[tuple[str, str], ...] = ()
    code: tuple[str, ...] = ()

    def message(self, repo_id: str) -> str:
        text = f"Hugging Face repo '{repo_id}' {self.summary}"
        if not self.code:
            return text
        lines: list[str] = []
        by_module: dict[str, list[str]] = {}
        for module, name in self.imports:
            by_module.setdefault(module, []).append(name)
        for module, names in by_module.items():
            lines.append(f"from {module} import {', '.join(names)}")
        lines.extend(self.code)
        return text + "\nUse:\n" + "\n".join(f"    {line}" for line in lines)


_NOT_LIBREYOLO = "LibreYOLO() does not load it."


def _class_call(what: str, cls: str, args: str, module: str = "libreyolo"):
    return HubRepoUsage(
        summary=f"holds {what}. {_NOT_LIBREYOLO}",
        imports=((module, cls),),
        code=(f"model = {cls}({args})",),
    )


def _build_hub_repo_usages() -> dict[str, HubRepoUsage]:
    vlm = "a vision-language model"
    ocr = "a document OCR model"
    ground = "a GUI/phrase grounding model"
    openvocab = "an open-vocabulary detector"
    sam = "a promptable segmentation model (SAM family)"
    gen = "a text-to-image generation pipeline"
    to3d = "an image-to-3D generation pipeline"
    det3d = "a monocular 3D detector"

    usages: dict[str, HubRepoUsage] = {}

    def add(repo: str, usage: HubRepoUsage) -> None:
        usages[repo] = usage

    # Vision-language, OCR and embedding models: LibreVLM(alias).
    for repo, alias, what in (
        ("LibreMoondream2", "moondream-2", vlm),
        ("LibreMoondream3", "moondream-3", vlm),
        ("LibreMolmo24b", "molmo2-4b", vlm),
        ("LibreMolmo28b", "molmo2-8b", vlm),
        ("LibreMolmo2o-7b", "molmo2-o-7b", vlm),
        ("LibreGemma4e2b", "gemma-4-e2b", vlm),
        ("LibreGemma4e4b", "gemma-4-e4b", vlm),
        ("SenseNovaVision7b", "sensenova-vision", vlm),
        ("LibreQwen3VLEmbedding2b", "qwen3-vl-embedding-2b",
         "a multimodal embedding model"),
        ("LibreDeepSeekOCR1", "deepseek-ocr", ocr),
        ("LibreDeepSeekOCR2", "deepseek-ocr-2", ocr),
        ("LibrePaddleOCRVL0.9b", "paddleocr-vl", ocr),
        ("LibreGLMOCR0.9b", "glm-ocr", ocr),
        ("LibreFalconOCR270m", "falcon-ocr", ocr),
    ):
        add(repo, _class_call(what, "LibreVLM", f'"{alias}"'))

    # Grounding: LibreGround(alias).
    for repo, alias in (
        ("LibreShowUI2b", "showui-2b"),
        ("LibreGroundFlorence2base", "florence-2-base"),
        ("LibreGroundQwen3VL2b", "qwen3-vl-2b"),
    ):
        add(repo, _class_call(ground, "LibreGround", f'"{alias}"'))

    # Open-vocabulary detectors: LibreOpenVocab(alias).
    for repo, alias in (
        ("LibreGroundingDINOt", "grounding-dino-tiny"),
        ("LibreGroundingDINOb", "grounding-dino-base"),
        ("LibreOWLv2b16", "owlv2-b16"),
        ("LibreOWLv2l14", "owlv2-l14"),
        ("LibreOMDetTurbot", "omdet-turbo"),
        ("LibreOVDEIMs", "ov-deim-s"),
        ("LibreOVDEIMm", "ov-deim-m"),
        ("LibreOVDEIMl", "ov-deim-l"),
    ):
        add(repo, _class_call(openvocab, "LibreOpenVocab", f'"{alias}"'))

    # Promptable segmentation: LibreSAM(alias).
    for repo, alias in (
        ("LibreSAMbase", "base"),
        ("LibreSAMlarge", "large"),
        ("LibreSAMhuge", "huge"),
        ("LibreSAM2tiny", "sam2-tiny"),
        ("LibreSAM2small", "sam2-small"),
        ("LibreSAM2base-plus", "sam2-base-plus"),
        ("LibreSAM2large", "sam2-large"),
        ("LibreSAM31large", "sam3.1"),
        ("LibreEdgeTAM", "edgetam"),
        ("LibreMobileSAM", "mobilesam"),
        ("LibrePicoSAM3", "picosam3"),
    ):
        add(repo, _class_call(sam, "LibreSAM", f'"{alias}"'))

    # Generation pipelines: LibreGen(alias).
    for size in (
        "1024-beta", "512", "512-sft", "512-sft-distilled", "512-dc-ae",
        "512-dc-ae-sft", "512-dc-ae-sft-distilled", "256", "256-sft",
    ):
        add(f"LibrePRX{size}", _class_call(gen, "LibreGen", f'"prx-{size}"'))
    add("LibrePRXPixel7b", _class_call(gen, "LibreGen", '"prxpixel-7b"'))
    for repo, alias in (
        ("LibreTRELLISl", "trellis"),
        ("LibreTRELLIS2-4b", "trellis2-4b"),
        ("LibreTripoSplat0.6b", "triposplat"),
        ("LibreLGM0.4b", "lgm"),
        ("LibreTripoSR", "triposr"),
        ("LibreCRM", "crm"),
        ("LibreDirect3DS2v11", "direct3d-s2"),
    ):
        add(repo, _class_call(to3d, "LibreGen", f'"{alias}"'))

    # Components downloaded by a pipeline, not standalone models.
    add("LibreImageDream", HubRepoUsage(
        summary=(
            "holds ImageDream, the multi-view diffusion stage of the LGM "
            f"pipeline, which downloads it as needed. {_NOT_LIBREYOLO}"
        ),
        imports=(("libreyolo", "LibreGen"),),
        code=('model = LibreGen("lgm")',),
    ))
    for repo, users in (
        ("LibreDINOv3vith16plus",
         'LibreGen("triposplat") and LibreGen("speridlabs-idol")'),
        ("LibreDINOv3vitl16", 'LibreGen("trellis2-4b")'),
    ):
        add(repo, HubRepoUsage(
            summary=(
                f"holds a DINOv3 image encoder, a component that {users} "
                f"download as needed, not a standalone model. {_NOT_LIBREYOLO}"
            ),
        ))

    # Monocular 3D detection and human mesh: their own classes.
    # DetAny3D and 3D-MOOD run inside their own upstream checkout and
    # interpreter (ADR 0022, ADR 0024).
    runtime = (
        'runtime_path="/path/to/{repo}", '
        'runtime_python="/path/to/{repo}/.venv/bin/python"'
    )
    add("LibreDetAny3D", _class_call(
        det3d, "LibreDetAny3D", runtime.format(repo="DetAny3D")
    ))
    add("LibreFCOS3D", _class_call(det3d, "LibreFCOS3D", ""))
    add("LibreWildDet3D", _class_call(det3d, "LibreWildDet3D", ""))
    for size in ("t", "b"):
        add(f"Libre3DMOOD{size}", _class_call(
            det3d, "Libre3DMOOD",
            f'size="{size}", ' + runtime.format(repo="3D-MOOD"),
        ))
    for repo, size in (
        ("LibreSAM3DBodyd3-mesh", "d3"),
        ("LibreSAM3DBodyh-mesh", "h"),
    ):
        add(repo, _class_call(
            "a SAM 3D Body human mesh model", "LibreSAM3DBody",
            f'size="{size}"', module="libreyolo.models.sam3dbody",
        ))

    # Tracking ReID weights: picked by name through the DeepOCSORT tracker.
    add("LibreReID-osnet", HubRepoUsage(
        summary=(
            "holds the OSNet ReID weights that the DeepOCSORT tracker "
            "downloads as needed (osnet_ain_x0_25, x0_5, x0_75, x1_0), not "
            "a detector checkpoint. LibreYOLO() does not load them. Pick the "
            "variant with embedder=..."
        ),
        imports=(("libreyolo", "LibreYOLO"),),
        code=(
            'model = LibreYOLO("LibreYOLO26n.pt")',
            (
                'results = model.track("video.mp4", tracker="deepocsort", '
                'embedder="osnet_ain_x0_5")'
            ),
        ),
    ))

    # ONNX files for other runtimes.
    add("librefacerec-det", HubRepoUsage(
        summary=(
            "holds the ONNX face detector that the face-recognition model "
            f"downloads as needed. {_NOT_LIBREYOLO}"
        ),
        imports=(("libreyolo", "LibreYOLO"),),
        code=('model = LibreYOLO("librefacerec-l")',),
    ))
    add("face-rfdetr-nano", HubRepoUsage(
        summary=(
            "holds an ONNX face detector for the face-blurring use case and "
            f"the browser demo, not a LibreYOLO checkpoint, so {_NOT_LIBREYOLO}"
        ),
    ))
    add("libreyolo-web", HubRepoUsage(
        summary=(
            "holds ONNX files for the LibreYOLO browser demo, not a LibreYOLO "
            f"checkpoint, so {_NOT_LIBREYOLO}"
        ),
    ))

    # Weights of families this version of LibreYOLO does not include.
    for size in ("t", "s", "m", "ns", "nm", "nl"):
        add(f"LibreDAMOYOLO{size}", HubRepoUsage(
            summary=(
                "holds DAMO-YOLO weights. DAMO-YOLO was removed from "
                f"LibreYOLO, so {_NOT_LIBREYOLO}"
            ),
        ))
    for size in ("s", "sp", "b"):
        add(f"LibrePAGE{size}-gazetarget", HubRepoUsage(
            summary=(
                "holds PAGE gaze-target weights. This version of LibreYOLO "
                f"does not include the PAGE family, so {_NOT_LIBREYOLO}"
            ),
        ))

    return {name.lower(): usage for name, usage in usages.items()}


#: Owner whose repos :data:`HUB_REPO_USAGES` describes.
LIBREYOLO_HUB_OWNER = "LibreYOLO"

#: LibreYOLO org repos ``LibreYOLO()`` does not load, keyed by lowercased repo
#: name. See :func:`hub_repo_usage`.
HUB_REPO_USAGES: dict[str, HubRepoUsage] = _build_hub_repo_usages()


def hub_repo_usage(repo_id: str) -> HubRepoUsage | None:
    """Return how to use ``repo_id`` if it is a LibreYOLO org repo that
    ``LibreYOLO()`` does not load, else None. Pure lookup, no network."""
    owner, _, name = repo_id.partition("/")
    if owner.lower() != LIBREYOLO_HUB_OWNER.lower():
        return None
    return HUB_REPO_USAGES.get(name.lower())


def resolve_hub_checkpoint(ref: HubRef, *, token: str | None = None) -> str:
    """Download the checkpoint for ``ref`` and return its local cache path."""
    usage = hub_repo_usage(ref.repo_id)
    if usage is not None:
        # Fail before any Hub call: these repos are often several GB.
        raise ValueError(usage.message(ref.repo_id))

    hub = _require_hub()
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    filename = ref.filename
    try:
        if filename is None:
            api = hub.HfApi(token=token)
            repo_files = api.list_repo_files(ref.repo_id, revision=ref.revision)
            filename = _select_repo_weight_file(list(repo_files), ref.repo_id)
        local_path = hub.hf_hub_download(
            repo_id=ref.repo_id,
            filename=filename,
            revision=ref.revision,
            token=token,
        )
    except GatedRepoError as exc:
        raise PermissionError(
            f"Hugging Face repo '{ref.repo_id}' is gated: request access on "
            f"its model page, then authenticate.\n{_auth_help(ref.repo_id)}"
        ) from exc
    except RepositoryNotFoundError as exc:
        raise FileNotFoundError(
            f"Hugging Face repo '{ref.repo_id}' was not found. Either the id "
            "is wrong, or the repo is private and you are not authenticated.\n"
            + _auth_help(ref.repo_id)
        ) from exc
    except RevisionNotFoundError as exc:
        raise FileNotFoundError(
            f"Revision '{ref.revision}' does not exist in Hugging Face repo "
            f"'{ref.repo_id}'."
        ) from exc
    except LocalEntryNotFoundError as exc:
        # Subclass of EntryNotFoundError, so it must be caught first. It means
        # "could not reach the Hub and it is not cached", which has nothing to
        # do with the file being absent from the repo.
        raise ConnectionError(
            f"Could not download '{filename or ref.repo_id}' from the Hugging "
            f"Face Hub and it is not in the local cache. Check your network "
            f"connection, or unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE if you "
            f"are in offline mode." + hf_unreachable_hint(exc)
        ) from exc
    except EntryNotFoundError as exc:
        raise FileNotFoundError(
            f"File '{filename}' does not exist in Hugging Face repo "
            f"'{ref.repo_id}'."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise PermissionError(
                f"Access to Hugging Face repo '{ref.repo_id}' was denied "
                f"(HTTP {status}).\n" + _auth_help(ref.repo_id)
            ) from exc
        raise

    logger.info(
        "Resolved Hugging Face model '%s' to %s", ref.repo_id, local_path
    )
    return local_path


def maybe_resolve_hub_reference(
    model_path: str, *, token: str | None = None
) -> str | None:
    """Return a local checkpoint path if ``model_path`` is a Hub reference."""
    ref = parse_hub_reference(model_path)
    if ref is None:
        return None
    return resolve_hub_checkpoint(ref, token=token)


# =============================================================================
# Pushing
# =============================================================================


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _card_names(names: Any) -> list[str]:
    """Return class names in class-index order.

    The checkpoint schema accepts ``names`` as a list or as a dict whose keys
    may be ints or their string forms, so normalize all three here. Sorting
    raw dict keys would order string keys lexicographically ("10" before
    "2") and indexing a list with them would raise.
    """
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    if not isinstance(names, dict):
        return []
    try:
        ordered = sorted(names.items(), key=lambda item: int(item[0]))
    except (TypeError, ValueError):
        ordered = list(names.items())
    return [str(value) for _, value in ordered]


def _yaml_scalar(value: Any) -> str:
    """Render a checkpoint-derived value as a safe single-line YAML scalar.

    Checkpoint metadata is attacker-controlled for any file you did not write
    yourself, and it is rendered into the card's front matter. Without this, a
    ``model_family`` carrying a newline could inject its own keys (forging,
    say, a permissive ``license:`` on non-permissive weights).
    """
    text = str(value)
    if _REPO_SEGMENT_RE.match(text):
        # Plain token (the normal case): emit it bare so cards stay readable.
        return text
    for char in ("\r", "\n", "\t"):
        text = text.replace(char, " ")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').strip() + '"'


def build_model_card(
    metadata: dict[str, Any],
    repo_id: str,
    *,
    license_id: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> str:
    """Render a model card (README.md) from LibreYOLO checkpoint metadata."""
    family = str(metadata.get("model_family", "unknown"))
    size = str(metadata.get("size", ""))
    task = str(metadata.get("task", "detect"))
    nc = metadata.get("nc")
    imgsz = metadata.get("imgsz")
    names = metadata.get("names") or {}
    version = metadata.get("libreyolo_version", "unknown")

    front: list[str] = ["---", "library_name: libreyolo"]
    pipeline_tag = _PIPELINE_TAGS.get(task)
    if pipeline_tag:
        front.append(f"pipeline_tag: {pipeline_tag}")
    if license_id:
        front.append(f"license: {_yaml_scalar(license_id)}")
    front.append("tags:")
    for tag in ("libreyolo", family, task):
        front.append(f"- {_yaml_scalar(tag)}")
    front.append("---")

    body: list[str] = [
        "",
        f"# {family}{size} ({task})",
        "",
        "LibreYOLO checkpoint (metadata schema v1.0). Load it directly:",
        "",
        "```python",
        "from libreyolo import LibreYOLO",
        "",
        f'model = LibreYOLO("{repo_id}")',
        'results = model.predict("image.jpg")',
        "```",
        "",
        "## Model details",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Family | `{family}` |",
        f"| Size | `{size}` |",
        f"| Task | `{task}` |",
        f"| Classes (nc) | {nc} |",
        f"| Input size (imgsz) | {imgsz} |",
        f"| LibreYOLO version | `{version}` |",
    ]
    if metadata.get("quant"):
        body.append("| Quantized | yes |")

    ordered_names = _card_names(names)
    if ordered_names:
        shown = ordered_names[:50]
        suffix = ", ..." if len(ordered_names) > 50 else ""
        body += [
            "",
            "## Classes",
            "",
            ", ".join(shown) + suffix,
        ]

    if metrics:
        body += ["", "## Metrics", "", "| Metric | Value |", "| --- | --- |"]
        for key in sorted(metrics):
            body.append(f"| {key} | {_format_metric(metrics[key])} |")

    body += [
        "",
        "---",
        "",
        "Trained and published with [LibreYOLO]"
        "(https://github.com/LibreYOLO/libreyolo).",
        "",
    ]
    return "\n".join(front + body)


def _validate_push_repo_id(repo_id: str) -> None:
    if not isinstance(repo_id, str) or not _is_valid_repo_id(repo_id):
        raise ValueError(
            f"Invalid Hugging Face repository id {repo_id!r}. Expected "
            "'owner/name', e.g. 'someuser/my-libreyolo26-finetune'."
        )


def assert_can_push(repo_id: str, *, private: bool = True, token: str | None = None):
    """Verify now that a later push to ``repo_id`` can succeed.

    Checking that *a* token exists proves nothing: a token scoped to another
    namespace passes that test and then fails after the run it was supposed to
    protect. So this resolves the identity behind the token, refuses a
    namespace the user cannot write to, and finally creates the repo, which is
    the only real proof of write access. The repo is therefore created up
    front rather than at the end of training.
    """
    hub = _require_hub()
    from huggingface_hub.errors import HfHubHTTPError

    _validate_push_repo_id(repo_id)
    api = hub.HfApi(token=token)
    try:
        identity = api.whoami()
    except Exception as exc:
        raise PermissionError(
            f"Could not verify Hugging Face credentials for '{repo_id}'.\n"
            + _auth_help(repo_id, write=True)
        ) from exc

    owner = repo_id.split("/")[0]
    namespaces = {identity.get("name")}
    namespaces.update(
        org.get("name") for org in identity.get("orgs", []) or [] if org
    )
    namespaces.discard(None)
    if owner not in namespaces:
        raise PermissionError(
            f"You cannot push to '{repo_id}': you are signed in as "
            f"'{identity.get('name')}' and '{owner}' is not your username or "
            f"one of your organizations ({sorted(namespaces)}).\n"
            f"{_auth_help(repo_id, write=True)}"
        )

    try:
        api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise PermissionError(
                f"Your token cannot write to '{repo_id}' (HTTP {status}). A "
                f"fine-grained token must grant write access to this "
                f"repository.\n{_auth_help(repo_id, write=True)}"
            ) from exc
        raise
    return api


def push_checkpoint_to_hub(
    checkpoint_path: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    token: str | None = None,
    commit_message: str | None = None,
    license_id: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> str:
    """Upload a LibreYOLO checkpoint file plus a generated model card.

    The checkpoint must carry schema v1.0 metadata (anything written by
    ``model.save`` or the trainer qualifies). Returns the repo URL.
    """
    from .serialization import (
        load_untrusted_torch_file,
        validate_checkpoint_metadata,
    )

    _validate_push_repo_id(repo_id)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    loaded = load_untrusted_torch_file(
        checkpoint_path, map_location="cpu", context="hub upload inspection"
    )
    errors = validate_checkpoint_metadata(loaded, strict=False)
    if errors:
        raise ValueError(
            f"Refusing to push '{checkpoint_path}': it is not a LibreYOLO "
            "schema v1.0 checkpoint (" + "; ".join(errors) + "). Load it and "
            "re-save with model.save() first."
        )
    metadata = {k: v for k, v in loaded.items() if k != "model"}

    hub = _require_hub()
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    card = build_model_card(
        metadata, repo_id, license_id=license_id, metrics=metrics
    )
    if commit_message is None:
        commit_message = (
            f"Upload {metadata.get('model_family', 'model')}"
            f"{metadata.get('size', '')} {metadata.get('task', '')} "
            "checkpoint with LibreYOLO"
        )

    try:
        api = hub.HfApi(token=token)
        repo_url = api.create_repo(
            repo_id, private=private, exist_ok=True, repo_type="model"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            readme_path = Path(tmp_dir) / "README.md"
            readme_path.write_text(card, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(checkpoint_path),
                path_in_repo=HUB_CHECKPOINT_FILENAME,
                repo_id=repo_id,
                commit_message=commit_message,
            )
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                commit_message="Update model card",
            )
    except RepositoryNotFoundError as exc:
        raise PermissionError(
            f"Could not access Hugging Face repo '{repo_id}'.\n"
            + _auth_help(repo_id, write=True)
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise PermissionError(
                f"Pushing to Hugging Face repo '{repo_id}' was denied "
                f"(HTTP {status}).\n" + _auth_help(repo_id, write=True)
            ) from exc
        raise

    url = str(getattr(repo_url, "url", None) or repo_url)
    logger.info("Pushed checkpoint to %s", url)
    return url


def push_model_to_hub(
    model,
    repo_id: str,
    *,
    private: bool = False,
    token: str | None = None,
    commit_message: str | None = None,
    license_id: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> str:
    """Save ``model`` as a v1.0 checkpoint and upload it to the Hub."""
    _validate_push_repo_id(repo_id)
    with tempfile.TemporaryDirectory() as tmp_dir:
        checkpoint_path = model.save(str(Path(tmp_dir) / HUB_CHECKPOINT_FILENAME))
        return push_checkpoint_to_hub(
            checkpoint_path,
            repo_id,
            private=private,
            token=token,
            commit_message=commit_message,
            license_id=license_id,
            metrics=metrics,
        )
