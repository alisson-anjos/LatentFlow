"""Node artwork and locales: serving headers, path checks and symlinks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from custom_modules_helpers import make_app, modroot, write_module  # noqa: F401  (modroot is a fixture)
from latentflow.core import custom_modules as cm
from latentflow.core.custom_modules.assets import ASSET_CSP


def test_asset_is_served_with_nosniff_and_csp(modroot) -> None:
    root, load = modroot
    write_module(root, "art", files={"assets/art_node.svg": "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"})
    assert load()["art"]["assets_loaded"] == 1
    res = TestClient(make_app()).get("/api/custom-modules/asset/art_node")
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["content-security-policy"] == ASSET_CSP
    assert res.headers["content-type"].startswith("image/svg+xml")


def test_assets_are_looked_up_by_name_only(modroot) -> None:
    root, load = modroot
    write_module(root, "art", files={"assets/art_node.svg": "<svg/>", "secret.txt": "x"})
    load()
    client = TestClient(make_app())
    for path in ("/api/custom-modules/asset/../secret", "/api/custom-modules/asset/..%2Fsecret", "/api/custom-modules/asset/%2e%2e"):
        assert client.get(path).status_code == 404
    assert cm.get_custom_module_asset("../secret") is None


def _symlink(link: Path, target: Path) -> None:
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")


def test_symlinks_leaving_the_module_are_ignored(modroot, tmp_path) -> None:
    root, load = modroot
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.svg").write_text("<svg>secret</svg>")
    (outside / "pt.json").write_text('{"ports": {"leak": "vazou"}}')
    mod = write_module(root, "linky", files={"assets/inner.svg": "<svg/>"})
    _symlink(mod / "assets" / "leak_node.svg", outside / "secret.svg")
    _symlink(mod / "assets" / "alias_node.svg", mod / "assets" / "inner.svg")
    _symlink(mod / "locales" / "pt.json", outside / "pt.json")
    _symlink(root / "linky_dir" / "assets", outside)
    load()
    assert cm.get_custom_module_asset("leak_node") is None
    assert cm.get_custom_module_asset("secret") is None
    assert cm.get_custom_module_locales() == {}
    # a symlink that stays inside the module keeps working, under its own name
    assert cm.get_custom_module_asset("alias_node") == (mod / "assets" / "inner.svg").resolve()
