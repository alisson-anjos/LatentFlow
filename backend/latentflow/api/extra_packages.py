"""Extra packages: what is installed, and installing one."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from latentflow.core import extra_packages

router = APIRouter(prefix="/api/extra-packages", tags=["extra packages"])


@router.get("")
def get_packages() -> list[dict[str, Any]]:
    return extra_packages.overview()


@router.post("/{name}/install")
def install_package(name: str) -> list[dict[str, Any]]:
    if name not in extra_packages.EXTRAS:
        raise HTTPException(status_code=404, detail="Unknown package.")
    extra_packages.install(name)
    return extra_packages.overview()
