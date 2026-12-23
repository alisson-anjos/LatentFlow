# LatentFlow `custom_modules/` (ComfyUI-Style Plugin Ecosystem)

Drop or `git clone` any community **Custom Node**, **Custom Model Adapter**, **Custom Loss**, or **Template Pack** right into this folder (or into `workspace/custom_modules/` when running inside Docker / RunPod / Vast.ai so your plugins persist across pod restarts!).

```bash
cd custom_modules
git clone https://github.com/someone/latentflow-my-custom-module.git
```

Restart LatentFlow — your new nodes, model adapters, templates, and optional translations are discovered and loaded **automatically**.

---

## How Dependencies Work (Like ComfyUI)
- If a custom module has a `requirements.txt`, install its dependencies into LatentFlow's venv:
  ```bash
  # Linux / WSL2 / RunPod
  backend/.venv/bin/pip install -r custom_modules/<module_name>/requirements.txt

  # Windows PowerShell
  .\backend\.venv\Scripts\pip install -r custom_modules\<module_name>\requirements.txt
  ```
- Or set `LATENTFLOW_AUTO_INSTALL_MODULES=true` to auto-install `requirements.txt` on startup.
- Broken modules or missing dependencies **never crash LatentFlow** — they are isolated, logged clearly, and reported at `GET /api/custom-modules`.

---

## Folder Structure of a Custom Module
See [`_example_module/`](./_example_module/) for a complete, ready-to-copy starter template!  
*(Folders starting with `_` or `.` are skipped by the loader — rename `_example_module` to `my_module` to activate it!)*

```text
custom_modules/my_module/
├── pyproject.toml         # Optional metadata (name, version, description, dependencies)
├── requirements.txt       # Optional pip dependencies (ComfyUI-compatible)
├── __init__.py            # Registers @register_node and/or register_model_plugin(...)
├── assets/                # Optional: custom node artwork or animations (<node_type>.svg / .gif / .webp / .png)
│   └── my_node.svg
├── templates/             # Optional: *.json workflows auto-added to Template Gallery
│   └── my_workflow.json
└── locales/               # Optional: multi-language translations (English works automatically!)
    └── pt.json            # {"nodes": {...}, "ports": {...}, "params": {...}, "tooltips": {...}}
```

### HTTP Routes (optional)
A module can add FastAPI routes by calling `register_module_router(router)` from its `__init__.py` (see [`_example_module/`](./_example_module/__init__.py)):

```python
from fastapi import APIRouter
from latentflow.core.custom_modules import register_module_router

router = APIRouter(prefix="/api/custom-modules/my-module")  # folder my_module: "_" and "-" are interchangeable
register_module_router(router)
```

- Routes must live under `/api/custom-modules/<folder>/`; they require the same authentication as every other `/api/*` route.
- Core routes always win. A router that leaves its namespace, shadows a core route or overlaps a route of a module loaded earlier is refused as a whole: the module keeps its nodes and other features, and the reason appears in `route_errors` at `GET /api/custom-modules`.
- An operator can let trusted modules declare routes anywhere under `/api/`, including ones that replace a core route, by listing their folders in `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES` (comma-separated). Auth-exempt paths (`/api/health`, `/api/auth/*`), paths outside `/api/` and websocket routes are refused even then.

### Custom Node Animations & Artwork
- By default, every custom node automatically gets a **looping 3D procedural wireframe diamond** tinted with your node's `accent` color (0 setup required).
- If you want a custom visual or looping animation for your node, drop `<node_type>.svg` (animated SVG), `<node_type>.webp`, `<node_type>.gif`, or `<node_type>.png` inside `custom_modules/my_module/assets/` — LatentFlow serves it automatically at `/api/custom-modules/asset/<node_type>`!

### Do I *have* to add translations?
**No!** English labels work automatically with zero extra files. If you want your custom module to also appear translated when users switch to Portuguese (`pt`), Spanish (`es`), Chinese (`zh`), or Russian (`ru`), just drop a `locales/<lang>.json` file inside your module — LatentFlow merges it automatically! `nodes` is keyed by node type; `ports` and `params` by the English label; `tooltips` by the full English description of a port or setting.

### Port tooltips
Hovering a port shows what flows through it. Give each `PortSpec` a `description` that says what the port does on your node and what to connect to it; a port without one shows a general text about its type, already translated.
