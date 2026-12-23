"""Finding and loading modules: metadata, templates, locales, skipped folders, failure isolation."""

from __future__ import annotations

from custom_modules_helpers import modroot, write_module  # noqa: F401  (modroot is a fixture)
from latentflow.core import custom_modules as cm


def test_module_metadata_templates_and_locales_are_loaded(modroot) -> None:
    root, load = modroot
    write_module(
        root,
        "sample",
        init="LOADED = True\n",
        files={
            "pyproject.toml": '[project]\nname = "sample-plugin"\nversion = "0.2.0"\ndescription = "Test"\n',
            "templates/t.json": '{"id": "t", "nodes": []}',
            "templates/not_a_workflow.json": "[1, 2]",
            "locales/pt.json": '{"nodes": {"sample_node": {"title": "Amostra"}}, "tooltips": {"The input.": "A entrada."}}',
        },
    )
    write_module(root, "_skipped", init="raise RuntimeError('must not run')\n")
    write_module(root, ".hidden", init="raise RuntimeError('must not run')\n")
    mods = load()
    assert list(mods) == ["sample"]
    rec = mods["sample"]
    assert (rec["name"], rec["version"], rec["status"]) == ("sample-plugin", "0.2.0", "loaded")
    assert rec["templates_loaded"] == 1 and rec["locales_loaded"] == 1
    tpl = cm.get_custom_module_templates()[0]
    assert tpl["_source_module"] == "sample-plugin" and tpl["badge"] == "Plugin · sample-plugin"
    assert cm.get_custom_module_locales()["pt"]["nodes"] == {"sample_node": {"title": "Amostra"}}
    assert cm.get_custom_module_locales()["pt"]["tooltips"] == {"The input.": "A entrada."}


def test_broken_modules_are_isolated(modroot) -> None:
    root, load = modroot
    write_module(root, "aa_missing", init="import definitely_not_installed_pkg_xyz\n", files={"requirements.txt": "x\n"})
    write_module(root, "bb_error", init="raise ValueError('boom')\n")
    write_module(root, "cc_ok", init="")
    mods = load()
    assert mods["aa_missing"]["status"] == "missing_dependency"
    assert "definitely_not_installed_pkg_xyz" in mods["aa_missing"]["error"]
    assert (mods["bb_error"]["status"], mods["bb_error"]["error"]) == ("error", "boom")
    assert mods["cc_ok"]["status"] == "loaded"


def test_first_root_wins_for_a_folder_name(modroot, tmp_path, monkeypatch) -> None:
    from latentflow.core.custom_modules import discovery

    root, load = modroot
    second = tmp_path / "workspace_modules"
    write_module(root, "dup", files={"pyproject.toml": '[project]\nname = "first"\n'})
    write_module(second, "dup", files={"pyproject.toml": '[project]\nname = "second"\n'})
    monkeypatch.setattr(discovery, "get_custom_module_roots", lambda: [root, second])
    assert load()["dup"]["name"] == "first"
