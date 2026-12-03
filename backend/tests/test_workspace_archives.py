import zipfile

from latentflow.api.workspace_archives import extract_into_sibling


def test_a_zip_unpacks_beside_itself_and_cannot_escape(tmp_path) -> None:
    archive = tmp_path / "data" / "set.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a/1.png", b"x")
        zf.writestr("1.txt", "caption")
        zf.writestr("../evil.txt", "no")
    folder, count = extract_into_sibling(archive, tmp_path.resolve())
    assert folder == tmp_path / "data" / "set" and count == 2
    assert (folder / "a" / "1.png").is_file() and not (tmp_path / "data" / "evil.txt").exists()
    again, _ = extract_into_sibling(archive, tmp_path.resolve())
    assert again.name == "set_2" and archive.is_file()
