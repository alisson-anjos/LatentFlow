# LatentFlow `custom_modules/`

Drop or `git clone` community modules into this folder (or into `workspace/custom_modules/` on
Docker / RunPod / Vast.ai so they persist across pod restarts) and restart LatentFlow. A module can
add nodes, backend routes, top bar / settings / inspector UI, node artwork, workflow templates and
translations, with no frontend rebuild.

```bash
cd custom_modules
git clone https://github.com/someone/latentflow-my-module.git
```

**The full standard (trust model, operator switches, route rules, UI spec, JS API v1, versioning,
theming, author checklist) is [docs/CUSTOM_MODULES.md](../docs/CUSTOM_MODULES.md).**

## Read this before installing a module

**Installing a module means running its code.** Its Python runs inside the LatentFlow backend with
full privileges, and its `web/index.js` runs in the Studio page with the logged-in user's access.
LatentFlow does not sandbox module code. Only install modules you trust and have read.

What LatentFlow does guarantee: a broken module never crashes startup or blanks the Studio, one
module cannot take over another module's routes or buttons or (unless an operator allows it) core
routes, data-only files
(assets, templates, locales, HTML panels) never run as code in the Studio, and operators can switch
modules off.

Templates are workflows: running one runs its nodes with the parameters the template carries, so
read a module's templates before running them.

## Operator switches (read at startup; restart after changing)

| Variable | Effect |
| :--- | :--- |
| `LATENTFLOW_DISABLE_CUSTOM_MODULES=true` | Run no module code at all. |
| `LATENTFLOW_DISABLED_MODULES=a,b` | Do not run the listed folders. |
| `LATENTFLOW_MODULE_ALLOWLIST=a,b` | Run only the listed folders. |
| `LATENTFLOW_AUTO_INSTALL_MODULES=true` | Off by default: `pip install -r requirements.txt` on startup. |
| `LATENTFLOW_MODULE_REQUIRE_HASHES=true` | Auto-install only hash-pinned requirements. |
| `LATENTFLOW_ALLOW_EXTERNAL_PANELS=true` | Allow external `http(s)` URLs for iframe panels. |
| `LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS=true` | Let auto-install accept global pip options (`--index-url`, `-e`, ...). Off by default. |
| `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES=a,b` | Let the listed folders replace core routes they collide with. |
| `LATENTFLOW_MODULE_STRICT_ROUTES=true` | Refuse the deprecated core-route overrides of modules without `[tool.latentflow] api_version` (e.g. `model_mapper`'s `/api/fs/*`, kept by default for compatibility). |

If a module's UI breaks the Studio, open the Studio with `?safe_mode=1` (or turn on safe mode in
**Settings → Plugins**): no module JavaScript is loaded until you turn it off. Safe mode does not
stop module Python; use the variables above for that.

Each module's status, warnings and runtime errors are shown in **Settings → Plugins**. The full
record (declared dependencies, mounted routes, install result) is returned by
`GET /api/custom-modules`.

## Dependencies

LatentFlow does not install anything unless the operator sets `LATENTFLOW_AUTO_INSTALL_MODULES=true`.
Read a module's `requirements.txt` first, then install by hand:

```bash
# Linux / WSL2 / RunPod
backend/.venv/bin/pip install -r custom_modules/<module_name>/requirements.txt

# Windows PowerShell
.\backend\.venv\Scripts\pip install -r custom_modules\<module_name>\requirements.txt
```

A module whose import fails with a missing package shows status `missing_dependency` with the
package name.

## Writing a module

Start from [`_example_module/`](./_example_module/): copy it, rename the folder (folders starting
with `_` or `.` are skipped by the loader) and restart. It shows the supported patterns:

- `pyproject.toml` with `[tool.latentflow] api_version = "1.0"`;
- one `APIRouter` under `/api/custom-modules/<your-module>/` (every route must start with `/api/`;
  routes that collide with core or another module are not mounted);
- a declarative `UIExtensionSpec` (slot `topbar`, `settings` or `inspector`) with an id namespaced
  by the folder, upgraded by `web/index.js` with a modal;
- `web/index.js` exporting `setup(api)` that registers a top bar action, a settings section and an
  inspector panel, styles them with the `lf-plugin-*` classes and `var(--lf-plugin-*)` tokens (raw
  Tailwind utility classes are not supported), and returns a teardown for **Reload UI**;
- a node and executor guarded against double registration;
- two declarative, data-only panels in `pyproject.toml` (`web/panel.html`, sandboxed iframe) for the
  settings and inspector slots;
- node artwork (`assets/example_color_balance.svg`) and a workflow template
  (`templates/example_color_balance.json`);
- `locales/` translations (`pt`, `es`, `ru`, `zh`).

It exercises every extension point on purpose: the contract tests load it, so a core change that
breaks any of them fails CI.

```text
custom_modules/my_module/
├── pyproject.toml     # metadata + [tool.latentflow] api_version / requires_latentflow / ui
├── requirements.txt   # optional, pinned pip dependencies
├── __init__.py        # optional: register_module_router, register_ui_extension, nodes, executors
├── web/index.js       # optional: setup(api) runtime UI (web/panel.html for sandboxed iframe panels)
├── assets/            # optional: <node_type>.svg|.gif|.webp|.png|.jpg|.jpeg node artwork
├── templates/         # optional: *.json workflows for the Template Gallery
└── locales/           # optional: <lang>.json with "nodes" / "ports" / "params"
```

Notes:

- Iframe panels (`panel_url`) run sandboxed in an opaque origin and cannot call the Studio API as
  the user; build UI that needs the API in `web/index.js`.
- `script_url` is deprecated and ignored; `web/index.js` is the only script entry.
- If two modules ship the same asset name or locale key, the first module in load order wins.
- **Reload UI** re-runs `web/index.js`; Python changes and added or removed modules need a restart.

Core contributors: the plugin contract is guarded by `backend/tests/test_custom_modules_*.py`,
`frontend/src/plugins/__tests__/`, `scripts/verify_plugin_contract.sh` and
`.github/workflows/plugin-contract.yml`. See section 13 of
[docs/CUSTOM_MODULES.md](../docs/CUSTOM_MODULES.md#13-for-core-contributors).
