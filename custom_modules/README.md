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
    └── pt.json            # {"nodes": {...}, "ports": {...}, "params": {...}}
```

### Custom Node Animations & Artwork
- By default, every custom node automatically gets a **looping 3D procedural wireframe diamond** tinted with your node's `accent` color (0 setup required).
- If you want a custom visual or looping animation for your node, drop `<node_type>.svg` (animated SVG), `<node_type>.webp`, `<node_type>.gif`, or `<node_type>.png` inside `custom_modules/my_module/assets/` — LatentFlow serves it automatically at `/api/custom-modules/asset/<node_type>`!

### Do I *have* to add translations?
**No!** English labels work automatically with zero extra files. If you want your custom module to also appear translated when users switch to Portuguese (`pt`), Spanish (`es`), Chinese (`zh`), or Russian (`ru`), just drop a `locales/<lang>.json` file inside your module — LatentFlow merges it automatically!
