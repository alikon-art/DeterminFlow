from __future__ import annotations

import pytest

from src.plugin_system import source_selection


def _probe(
    url: str,
    commit: str,
    elapsed: float,
    error: str = "",
) -> source_selection._GitSourceProbe:
    return source_selection._GitSourceProbe(
        url=url,
        commit=commit,
        elapsed_seconds=elapsed,
        error=error,
    )


def test_probe_exact_commit_checks_advertised_refs(monkeypatch) -> None:
    commit = "a" * 40

    def run(args, **kwargs):
        assert "HEAD" in args
        assert "refs/heads/*" in args
        assert "refs/tags/*" in args
        return source_selection.subprocess.CompletedProcess(
            args,
            0,
            stdout=f"{commit}\tHEAD\n{commit}\trefs/heads/main\n",
            stderr="",
        )

    monkeypatch.setattr(source_selection.subprocess, "run", run)

    probe = source_selection._probe_git_source(
        "https://github.example/plugins.git",
        commit,
        git_binary="git",
        timeout_seconds=1,
    )

    assert probe.commit == commit
    assert probe.error == ""


def test_prefers_mirror_at_primary_commit_even_when_primary_is_faster(monkeypatch) -> None:
    commit = "a" * 40
    probes = {
        "https://github.example/plugins.git": _probe(
            "https://github.example/plugins.git", commit, 0.1
        ),
        "https://gitee.example/plugins.git": _probe(
            "https://gitee.example/plugins.git", commit, 0.4
        ),
    }
    monkeypatch.setattr(
        source_selection,
        "_probe_git_source",
        lambda url, ref, **kwargs: probes[url],
    )

    selected = source_selection.select_git_source(probes, "main")

    assert selected.url == "https://gitee.example/plugins.git"
    assert selected.commit == commit


def test_rejects_fast_mirror_when_primary_has_newer_commit(monkeypatch) -> None:
    primary = "b" * 40
    probes = {
        "https://github.example/plugins.git": _probe(
            "https://github.example/plugins.git", primary, 0.4
        ),
        "https://gitee.example/plugins.git": _probe(
            "https://gitee.example/plugins.git", "a" * 40, 0.1
        ),
    }
    monkeypatch.setattr(
        source_selection,
        "_probe_git_source",
        lambda url, ref, **kwargs: probes[url],
    )

    selected = source_selection.select_git_source(probes, "main")

    assert selected.url == "https://github.example/plugins.git"
    assert selected.commit == primary


def test_uses_primary_when_preferred_mirror_is_unavailable(monkeypatch) -> None:
    commit = "b" * 40
    probes = {
        "https://github.example/plugins.git": _probe(
            "https://github.example/plugins.git", commit, 0.2
        ),
        "https://gitee.example/plugins.git": _probe(
            "https://gitee.example/plugins.git", "", 0.1, "offline"
        ),
    }
    monkeypatch.setattr(
        source_selection,
        "_probe_git_source",
        lambda url, ref, **kwargs: probes[url],
    )

    selected = source_selection.select_git_source(probes, "main")

    assert selected.url == "https://github.example/plugins.git"
    assert selected.commit == commit


def test_uses_mirror_when_primary_is_unavailable(monkeypatch) -> None:
    probes = {
        "https://github.example/plugins.git": _probe(
            "https://github.example/plugins.git", "", 0.2, "offline"
        ),
        "https://gitee.example/plugins.git": _probe(
            "https://gitee.example/plugins.git", "c" * 40, 0.3
        ),
    }
    monkeypatch.setattr(
        source_selection,
        "_probe_git_source",
        lambda url, ref, **kwargs: probes[url],
    )

    selected = source_selection.select_git_source(probes, "main")

    assert selected.url == "https://gitee.example/plugins.git"


def test_fails_when_all_sources_are_unavailable(monkeypatch) -> None:
    urls = (
        "https://github.example/plugins.git",
        "https://gitee.example/plugins.git",
    )
    monkeypatch.setattr(
        source_selection,
        "_probe_git_source",
        lambda url, ref, **kwargs: _probe(url, "", 0.1, "offline"),
    )

    with pytest.raises(ValueError, match="所有拉取地址均不可用"):
        source_selection.select_git_source(urls, "main")


def test_probe_historical_commit_remains_a_checkout_candidate(monkeypatch):
    monkeypatch.setattr(source_selection.subprocess, "run", lambda args, **kw:
        source_selection.subprocess.CompletedProcess(args, 0, stdout=f"{'b' * 40}\tHEAD\n", stderr=""))
    result = source_selection._probe_git_source("https://example.invalid/plugins.git", "a" * 40,
        git_binary="git", timeout_seconds=1)
    assert result.commit == "a" * 40


# --- Merged from test_plugin_dependencies.py ---
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.extension_api import ExtensionManifest
from src.plugin_system.dependencies import (
    PluginDependencyError,
    install_plugin_requirements,
)


def test_install_plugin_requirements_uses_argv_and_current_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("example==1.0\n", encoding="utf-8")
    observed = {}

    def run(command, **kwargs):
        observed["command"] = command
        observed["kwargs"] = kwargs
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "src.plugin_system.dependencies.shutil.which",
        lambda name: "/usr/local/bin/uv",
    )
    monkeypatch.setattr(
        "src.plugin_system.dependencies.subprocess.run",
        run,
    )
    manifest = ExtensionManifest(
        extension_id="demo",
        name="Demo",
        version="1.0.0",
        base_path=tmp_path,
        requirements="requirements.txt",
    )

    install_plugin_requirements(manifest)

    assert observed["command"][0:3] == [
        "/usr/local/bin/uv",
        "pip",
        "install",
    ]
    assert observed["command"][-2:] == ["-r", str(requirements)]
    assert observed["kwargs"]["cwd"] == tmp_path
    assert observed["kwargs"]["check"] is True
    assert observed["kwargs"].get("shell") is not True


def test_install_plugin_requirements_rejects_symlink_escape(tmp_path: Path):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    outside = tmp_path / "requirements.txt"
    outside.write_text("example==1.0\n", encoding="utf-8")
    (plugin / "requirements.txt").symlink_to(outside)
    manifest = ExtensionManifest(
        extension_id="demo",
        name="Demo",
        version="1.0.0",
        base_path=plugin,
        requirements="requirements.txt",
    )

    with pytest.raises(PluginDependencyError, match="必须位于 Plugin 目录内"):
        install_plugin_requirements(manifest)


def test_install_plugin_requirements_skips_satisfied_shared_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("httpx>=0.27,<1\n", encoding="utf-8")
    manifest = ExtensionManifest(
        extension_id="demo",
        name="Demo",
        version="1.0.0",
        base_path=tmp_path,
        requirements="requirements.txt",
    )
    monkeypatch.setattr(
        "src.plugin_system.dependencies.metadata.version",
        lambda name: "0.28.1" if name == "httpx" else "0",
    )
    monkeypatch.setattr(
        "src.plugin_system.dependencies.subprocess.run",
        lambda *args, **kwargs: pytest.fail("satisfied requirements invoked pip"),
    )

    install_plugin_requirements(manifest)
