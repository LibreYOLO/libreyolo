import logging
import os
import shutil
import urllib.request
from urllib.parse import urlparse

import pytest


_LOCAL_HTTP_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _is_external_http_url(url) -> bool:
    raw_url = getattr(url, "full_url", url)
    parsed = urlparse(str(raw_url))
    return parsed.scheme in {"http", "https"} and parsed.hostname not in _LOCAL_HTTP_HOSTS


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "e2e: mark test as end-to-end (requires GPU and datasets)"
    )
    config.addinivalue_line(
        "markers", "unit: mark test as unit test (fast, no external deps)"
    )
    config.addinivalue_line(
        "markers", "external_data: test requires external datasets, weights, or staged large files"
    )
    config.addinivalue_line(
        "markers", "network: test intentionally uses non-local network access"
    )


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"_rep_{rep.when}", rep)


@pytest.fixture(autouse=True)
def _cleanup_passing_tmp_path(request):
    """Remove per-test tmp_path files right after passing tests.

    Export and training unit tests write tens of megabytes of checkpoints and
    ONNX/TorchScript artifacts per test. Keeping every tmp_path until session
    end accumulates ~9-10 GB across the full suite and overflows small /tmp
    tmpfs mounts (e.g. Ubuntu 26.04 GitHub runners). Failed tests keep their
    tmp_path intact for debugging.
    """
    yield
    rep_setup = getattr(request.node, "_rep_setup", None)
    rep_call = getattr(request.node, "_rep_call", None)
    if (rep_setup and rep_setup.failed) or (rep_call and rep_call.failed):
        return
    tmp_path = request.node.funcargs.get("tmp_path")
    if tmp_path is not None:
        shutil.rmtree(tmp_path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _restore_library_logger():
    """Undo what CLI tests do to the library logger.

    The CLI stops it from passing messages on, which would hide them from
    ``caplog`` in every later test of the same process.
    """
    logger = logging.getLogger("libreyolo")
    level, propagate, handlers = logger.level, logger.propagate, logger.handlers[:]
    yield
    logger.setLevel(level)
    logger.propagate = propagate
    logger.handlers[:] = handlers


@pytest.fixture(autouse=True)
def _block_external_http_in_pr_gate(request, monkeypatch):
    """Keep PR-gate unit tests hermetic while allowing localhost sockets."""
    if os.environ.get("LIBREYOLO_PR_GATE") != "1":
        return
    if request.node.get_closest_marker("network"):
        return

    def fail_if_external(url):
        if _is_external_http_url(url):
            pytest.fail(
                "External HTTP is blocked in the LibreYOLO PR gate. "
                "Use a local fixture, or mark the test as network and keep it "
                "out of the PR-gate marker expression."
            )

    try:
        import requests
    except ImportError:
        requests = None

    if requests is not None:
        original_request = requests.sessions.Session.request

        def guarded_request(self, method, url, *args, **kwargs):
            fail_if_external(url)
            return original_request(self, method, url, *args, **kwargs)

        monkeypatch.setattr(requests.sessions.Session, "request", guarded_request)

    original_urlopen = urllib.request.urlopen
    original_urlretrieve = urllib.request.urlretrieve

    def guarded_urlopen(url, *args, **kwargs):
        fail_if_external(url)
        return original_urlopen(url, *args, **kwargs)

    def guarded_urlretrieve(url, *args, **kwargs):
        fail_if_external(url)
        return original_urlretrieve(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", guarded_urlopen)
    monkeypatch.setattr(urllib.request, "urlretrieve", guarded_urlretrieve)
