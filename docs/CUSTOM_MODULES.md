# Custom Modules — the LatentFlow plugin standard (plugin API 1.x)

This document is the contract between LatentFlow and community **custom modules**: folders under
`custom_modules/` (or `workspace/custom_modules/`) that add nodes, backend routes, UI extensions,
node artwork, workflow templates and translations without rebuilding the Studio.

- Module authors: read [Trust model](#1-trust-model), [Module layout](#3-module-layout-and-loading),
  [Backend contract](#5-backend-contract), [Plugin JS API v1](#7-plugin-js-api-v1) and the
  [author checklist](#12-author-checklist).
- Operators: read [Trust model](#1-trust-model), [Operator controls](#2-operator-controls) and
  [Dependencies and supply chain](#4-dependencies-and-supply-chain).
- Core contributors: read [For core contributors](#13-for-core-contributors) before touching
  `backend/latentflow/core/custom_modules.py`, `frontend/src/plugins/`, the plugin CSS in
  `frontend/src/index.css`, or any component that mounts a plugin slot.

Reference implementation: [`custom_modules/_example_module/`](../custom_modules/_example_module/).
Source of truth: `backend/latentflow/core/custom_modules.py` (`PLUGIN_API_VERSION`) and
`frontend/src/plugins/types.ts` (`PLUGIN_API_VERSION`). Both are `1.0` today.

---

## 1. Trust model

**Installing a module means running its code.** Say this to anyone who asks whether a module is
"safe".

- A module's Python (`__init__.py` and everything it imports) runs **inside the LatentFlow backend
  process** with the same privileges as LatentFlow: it can read the workspace, the SQLite database
  (including secrets stored in `app_config`), environment variables and model files, start
  processes, make network calls, and monkeypatch core code.
- A module's `web/index.js` is `import()`ed **into the Studio page** and runs with the same
  privileges as the Studio UI: it can call every authenticated `/api/*` route as the logged-in user
  and read or change anything in the page.
- Nothing in LatentFlow sandboxes module Python or module JavaScript. Only install modules you
  trust and have read.

What the host **does** guarantee:

| Goal | How |
| :--- | :--- |
| Data-only content never gains code execution | Assets, templates and locales are read as data, and templates and locales are type-checked before the Studio sees them (a malformed one is skipped with a warning, so it cannot break the template gallery or crash the UI). Module files are served with `X-Content-Type-Options: nosniff`; assets and non-HTML/JS/CSS web files (e.g. SVG) get `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; sandbox`; HTML from `web/` gets `Content-Security-Policy: sandbox allow-scripts allow-forms`. Declarative panels render only in iframes with `sandbox="allow-scripts allow-forms"` (no `allow-same-origin`). Symlinks that leave the module's `assets/`, `templates/`, `locales/` or `web/` folder are ignored. **Caveat:** a template is a workflow. Running it runs its nodes with the parameters the template carries, so read a module's templates before you run them. |
| One module cannot hijack another module or core (by accident) | Module routes are mounted after every core route. A router is not mounted if a `(method, path)` collides with core or with another module, or if one of its path patterns (e.g. `/api/custom-modules/{name}/state`) would capture a route of a module mounted after it. Reserved `/api/custom-modules` paths and the auth-exempt paths (`/api/health`, `/api/auth/status`, `/api/auth/login`, any method) cannot be claimed. Modules written before plugin API 1.0 keep their old core overrides, with a warning ([section 5.2](#52-route-rules)). Module Python runs with full privileges, so these rules protect against mistakes, not against a malicious module. UI extension ids belong to the module that registered them first, on the backend and in the browser. A module cannot claim another `module_folder`. |
| A broken module never crashes or blanks the Studio | Each module loads in its own `try/except` (including `SystemExit`); a failure marks only that module and rolls back what it registered. In the browser every module callback runs inside error isolation and React error boundaries. |
| Operators have kill switches | Environment variables to disable all, some, or all-but-allowlisted modules (no module code runs), and browser **safe mode** (no module JavaScript runs). |
| Core refactors do not silently break modules | A versioned contract (`PLUGIN_API_VERSION`), additive-only record/payload keys, a frozen JS API object, a stable style contract and stable test anchors, all guarded by tests and CI. |

What the host does **not** do:

- It does not limit what module Python can do once imported (it can still register nodes and
  executors, and those are **not** rolled back if the module later fails).
- It does not authenticate **websocket** routes a module adds; the HTTP auth middleware only covers
  HTTP requests under `/api/`. The module must authenticate its own websockets (a warning is
  recorded).
- It does not verify module authorship, signatures or dependency integrity (see
  [section 4](#4-dependencies-and-supply-chain) for what operators can do).
- Safe mode stops module JavaScript only. Module Python keeps running until the module is disabled
  through the environment and the server is restarted.

---

## 2. Operator controls

All switches are read when modules are discovered, at server startup. Change them and **restart**.
Flags accept `1`, `true`, `yes` or `on`. Lists are comma-separated **folder names**.

| Variable | Effect |
| :--- | :--- |
| `LATENTFLOW_DISABLE_CUSTOM_MODULES=true` | No module code runs and no module web files are served. Every module is listed with status `disabled`. |
| `LATENTFLOW_DISABLED_MODULES=a,b` | The listed folders get status `disabled`; their code does not run. |
| `LATENTFLOW_MODULE_ALLOWLIST=a,b` | When set, only the listed folders may load; every other folder gets status `disabled`. |
| `LATENTFLOW_AUTO_INSTALL_MODULES=true` | Off by default. Runs `pip install -r requirements.txt` for each enabled module with an `__init__.py`, before importing it (5-minute timeout). LatentFlow's own installed dependencies are pinned with a pip constraints file (`-c`), so a module cannot upgrade, downgrade or replace them; a conflicting requirement makes the install fail instead. A `requirements.txt` with global pip options (`--index-url`, `--extra-index-url`, `--find-links`, `--trusted-host`, `-e`, `-r`, `-c`, ...) or a URL/path instead of a package name is not installed. The result is stored in the module record's `install` field; a failure is a warning, never a crash. |
| `LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS=true` | Lets auto-install accept those global pip options. Off by default. |
| `LATENTFLOW_MODULE_REQUIRE_HASHES=true` | Adds `--require-hashes` to that auto-install, so every requirement must be pinned with `--hash=`. |
| `LATENTFLOW_ALLOW_EXTERNAL_PANELS=true` | Allows absolute `http(s)://` URLs in a UI extension's `panel_url`. Off by default. External `script_url` is never allowed. |
| `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES=a,b` | Lets the listed folders replace core routes they collide with exactly (only the colliding routes are placed in front of core). Use only for a module you trust to replace core behaviour. A warning is recorded. |
| `LATENTFLOW_MODULE_STRICT_ROUTES=true` | Refuses the deprecated legacy override: modules without `[tool.latentflow] api_version` can then no longer replace core routes (see [section 5.2](#52-route-rules)). Folders listed in `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES` still can. |

A disabled module has `status: "disabled"` and a `disabled_reason` in `GET /api/custom-modules`.

### Browser safe mode

Safe mode stops the Studio from importing any module `web/index.js`. Declarative UI (buttons and
sandboxed iframe panels from `UIExtensionSpec` / `pyproject.toml`) still renders, because it is
data only.

- Turn it on for one visit with `?safe_mode=1` (or `?safe_mode=true`) in the Studio URL.
- Turn it on persistently from **Settings → Plugins** (stored as `localStorage`
  `latentflow_plugins_safe_mode=1`); the same banner turns it off and reloads the page.

Use safe mode first when a module's UI breaks the Studio; use the environment variables when the
problem is in Python, or to keep a module off.

### Module statuses

`GET /api/custom-modules` and **Settings → Plugins** report one status per module:

| Status | Meaning | Code ran? |
| :--- | :--- | :--- |
| `loaded` | Loaded and active. Non-fatal problems are listed in `warnings`. | yes |
| `missing_dependency` | Import raised `ModuleNotFoundError`; `error` names the package. Everything it registered was rolled back. | partly (until the failing import) |
| `error` | Invalid folder name, import-name clash, an exception while loading, a route-policy violation, or a failure while mounting its routes. Rolled back. | possibly |
| `incompatible` | `[tool.latentflow] api_version` or `requires_latentflow` is not met. | no |
| `disabled` | Turned off by an operator switch (`disabled_reason`). | no |

---

## 3. Module layout and loading

```text
custom_modules/my_module/
├── pyproject.toml     # optional: [project] metadata, [tool.latentflow] contract keys, declarative UI
├── requirements.txt   # optional: pinned pip dependencies (only auto-installed if the operator opts in)
├── __init__.py        # optional: registers routes, UI extensions, nodes, executors
├── web/               # optional: served at /api/custom-modules/web/my_module/...
│   ├── index.js       # optional: ES module exporting setup(api) (the only script entry)
│   └── panel.html     # optional: sandboxed iframe panel
├── assets/            # optional: <node_type>.svg|.gif|.webp|.png|.jpg|.jpeg node artwork
├── templates/         # optional: *.json workflows with a "nodes" key, added to the Template Gallery
└── locales/           # optional: <lang>.json with "nodes" / "ports" / "params" sections
```

Discovery and loading, in order:

1. Roots are `custom_modules/` then `workspace/custom_modules/` (the persistent volume in Docker /
   RunPod / Vast.ai). Folders are processed in sorted order; a folder name already seen in an
   earlier root is skipped.
2. Folders starting with `_` or `.` are skipped (that is why `_example_module` is inactive until
   renamed).
3. The folder name must match `^[A-Za-z0-9][A-Za-z0-9_.-]*$` and be at most 100 characters,
   otherwise the module is `error` and no code runs. It is imported as
   `latentflow_custom_<folder with non-word characters replaced by _>`; two folders mapping to the
   same import name (e.g. `foo-bar` and `foo_bar`) make the later one `error`.
4. Operator switches (`disabled`) and the compatibility check (`incompatible`) run before any code.
5. Declarative UI from `[tool.latentflow] ui` is registered.
6. If `__init__.py` exists: optional dependency install, import, then routers are collected from
   `register_module_router(...)` calls and from module attributes `router` (one `APIRouter`) and
   `routers` (list, tuple, set, dict values, or a single `APIRouter`), and UI extensions from a
   module attribute `UI_EXTENSIONS` (list of `UIExtensionSpec`).
7. Router policy is checked ([section 5.2](#52-route-rules)); a violation makes the module `error`.
8. Templates, locales, assets and the `web/` folder are staged and merged only if the module
   loaded. **First module wins**: if two modules provide the same asset name or locale key, the
   one earlier in load order keeps it and the later one gets a warning.
9. After all core routes exist, `main.py` calls `mount_custom_module_routers(app)`.

Web files and assets of a module that did not load are not served.

---

## 4. Dependencies and supply chain

- **Auto-install is off by default.** By default LatentFlow never runs `pip` for a module. The
  operator installs dependencies by hand after reading them:
  ```bash
  backend/.venv/bin/pip install -r custom_modules/<module>/requirements.txt
  ```
- **Audit before installing.** Each module record has `declared_dependencies` with the
  `pyproject` (`[project] dependencies`) and `requirements_txt` lines, read as text only, also
  listed under the module in **Settings → Plugins**. Check them before enabling auto-install or
  installing by hand.
- **Core packages are protected.** Auto-install pins LatentFlow's own dependencies with a
  constraints file and refuses requirement files that change the package index or pull in other
  files (unless `LATENTFLOW_MODULE_ALLOW_PIP_OPTIONS=true`). This does not vet the packages a module
  adds; it only stops a module from replacing what core relies on.
- **Pin and hash.** Authors should pin exact versions. Operators who enable auto-install should
  also set `LATENTFLOW_MODULE_REQUIRE_HASHES=true`, which makes pip refuse any requirement without
  a matching `--hash=` (generate them with `pip-compile --generate-hashes` or `pip hash`).
- **Install output is recorded.** A failed or timed-out install shows up in the record's `install`
  field and in `warnings`.
- **Prefer an allowlist** on shared or cloud pods: `LATENTFLOW_MODULE_ALLOWLIST=<folders you
  reviewed>`, so a module dropped into `workspace/custom_modules/` does not run until reviewed.

### Responding to a compromised module or dependency (0-day)

1. **Stop the code from running:** set `LATENTFLOW_DISABLED_MODULES=<folder>` (or
   `LATENTFLOW_DISABLE_CUSTOM_MODULES=true`) and **restart** the server. Disabled modules run no
   Python and serve no web files. For a UI-only problem you can use browser safe mode immediately
   while you restart.
2. **Remove what it installed:** disabling a module does not uninstall packages it put in the venv.
   `pip uninstall` the affected packages, or rebuild the venv / container image.
3. **Assume exposure:** module code had backend privileges. Rotate API keys and passwords stored in
   **Settings** (`app_config`) or the environment, and review the workspace for unexpected files.
4. **Update and re-enable** only after a fixed version is published and reviewed.

---

## 5. Backend contract

### 5.1 Python API

Import from `latentflow.core.custom_modules` (names listed in its `__all__`):

| Name | Purpose |
| :--- | :--- |
| `PLUGIN_API_VERSION` | Contract version string (`"1.0"`). |
| `UIExtensionSpec` | Dataclass for a declarative UI extension ([section 6](#6-ui-extension-spec)). |
| `register_module_router(router)` | Register a `fastapi.APIRouter`. Anything else is ignored with a warning. Registering the same router twice is a no-op. Returns the router. |
| `register_ui_extension(spec)` | Register a `UIExtensionSpec`. Returns the **validated copy** (or the original object if it was rejected). |
| `discover_and_load_custom_modules()`, `mount_custom_module_routers(app)`, `create_custom_modules_router()`, `get_*` | Used by core and tests; modules should not call them. |

Call the registration functions at import time of `__init__.py`. They attach everything to the
module currently being loaded; a `module_folder` you pass is ignored.

Nodes and executors are registered with the normal core decorators (`@register_node`,
`@executor("type")`, see [EXTENDING_NODES_AND_BACKENDS.md](./EXTENDING_NODES_AND_BACKENDS.md)). Guard
them against double registration, as the example does, because tests re-import modules.

### 5.2 Route rules

Checked when the module loads and again when routes are mounted:

- Every route must start with `/api/`, so the authentication middleware covers it. A route outside
  `/api/` makes the module `error`. Routes of sub-routers included into a module router are
  checked too, with their full path.
- A route that would answer an auth-exempt path (`/api/health`, `/api/auth/status`,
  `/api/auth/login`), with any method and also through a pattern such as `/api/{name}`, makes the
  module `error`: the middleware skips authentication for those paths whatever the method.
- Reserved for core (module `error` if claimed): `/api/custom-modules`, `/api/custom-modules/`,
  `/api/custom-modules/locales`, `/api/custom-modules/asset`, `/api/custom-modules/web` and
  anything under `/api/custom-modules/asset/` or `/api/custom-modules/web/`.
- **Use `/api/custom-modules/<your-module>/...`.** Other `/api/` paths are accepted for
  compatibility with a warning.
- Module routes are mounted **after** all core routes. A router with any `(method, path)` that
  equals a core route or a route already mounted by another module is **not mounted** (the module
  stays loaded and gets a warning); the first module in load order keeps the path. An operator can
  allow a specific module to override core with `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES`.
- A router is also not mounted when one of its path patterns would capture a route of another
  module mounted after it (e.g. `GET /api/custom-modules/{name}/state` would answer
  `GET /api/custom-modules/other/state`). Keep patterns under your own literal prefix.
- **Legacy modules (deprecated).** Before plugin API 1.0, module routers were mounted in front of
  core, and some modules rely on replacing a core route (e.g. `model_mapper`'s `GET /api/fs/browse`,
  `/api/fs/preview`, `/api/fs/download`). A module that declares no `[tool.latentflow] api_version`
  keeps that behaviour for routes that equal a core `(method, path)`: only those routes are put in
  front of core, the rest of its router is appended as usual, and a deprecation warning is
  recorded. A module that declares `api_version` gets the strict rule above. Operators can refuse
  legacy overrides with `LATENTFLOW_MODULE_STRICT_ROUTES=true`. This compatibility path will be
  removed in plugin API 2.0: move such routes under `/api/custom-modules/<your-module>/`.
- Routes are mounted from a copy of the router taken at mount time. Routes added to a module
  router after startup are not served.
- A warning is also recorded when a core path pattern (e.g. `/api/runs/{run_id}`) would match a
  module path first, making it unreachable.
- Websocket routes are allowed with a warning: authenticate them yourself.
- The module record's `routes` lists what was actually mounted, as `"METHOD /path"` strings.

### 5.3 `pyproject.toml` keys

```toml
[project]
name = "latentflow-my-module"      # record "name" (defaults to the folder name)
version = "0.1.0"                  # record "version"
description = "..."
dependencies = []                  # reported in declared_dependencies.pyproject, never installed

[tool.latentflow]
api_version = "1.0"                # plugin API this module targets
requires_latentflow = ">=1.0.20"   # optional LatentFlow version requirement

[[tool.latentflow.ui]]             # optional declarative UI, one table per extension
id = "my_module.panel"
title = "My Panel"
slot = "settings"                  # topbar | settings | inspector
panel = "panel.html"               # or panel_url; resolved inside this module's web/
node_types = ["my_node"]           # inspector slot only
```

- `api_version`: the major must equal LatentFlow's, and it must not be newer than LatentFlow's
  (`1.1` on a LatentFlow that provides `1.0` is `incompatible`). Omitting it is accepted.
- `requires_latentflow`: comma-separated clauses with `>=`, `<=`, `>`, `<`, `==` or `!=` and numeric
  versions (no pre-release tags), e.g. `">=1.0.20,<2"`.
- An unparseable `pyproject.toml` or a wrongly typed value becomes a warning, not a crash.

### 5.4 Data files

- **Assets:** `assets/<node_type>.<svg|gif|webp|png|jpg|jpeg>`, served at
  `/api/custom-modules/asset/<node_type>` and shown by `NodeArtwork`. If the image fails to load,
  the Studio falls back to the built-in artwork.
- **Templates:** `templates/*.json` objects whose `nodes` is a list of objects, each with a
  string `id` and `type` (and `params` an object, if present); `edges`, if present, is a list of
  objects; `id`, `name`, `description` and `badge`, if present, are strings. Anything else is
  skipped with a warning. `badge` defaults to `Plugin · <name>` and `_source_module` is set to the
  module name.
- **Locales:** `locales/<lang>.json` (`<lang>` is a language code such as `pt` or `pt-br`) with
  optional `nodes`, `ports` and `params` sections, served merged at `/api/custom-modules/locales`.
  `nodes.<type>` is an object with string `title` and `desc` (`description` is accepted too);
  `ports` and `params` map a label to a string. Other values are dropped with a warning; strings
  are capped at 2000 characters. A module cannot replace the title of a **core** node in a language
  the Studio ships (`en`, `pt`, `es`, `ru`, `zh`), but may add one for other languages. Port and
  parameter labels are shared by core and modules and are not owner-checked. English labels come
  from the node specs.

### 5.5 Record and payload

`GET /api/custom-modules` returns `{modules, ui_extensions, asset_types, api_version}`. Each module
record has at least: `folder`, `name`, `version`, `description`, `path`, `has_requirements`,
`has_pyproject`, `status`, `error`, `templates_loaded`, `locales_loaded`, `assets_loaded`,
`asset_types`, `web_entry`, `ui_extensions`, `warnings`, `api_version`, `requires_latentflow`,
`declared_dependencies`, `install`, `routes`, `has_python_entry`, `disabled_reason`.

These keys are only ever added to, never removed or renamed within a major (see
[section 9](#9-versioning-and-deprecation-policy)).

---

## 6. UI extension spec

`UIExtensionSpec` (Python) or a `[[tool.latentflow.ui]]` table. Declarative extensions are data:
they never load scripts. Validation happens on the backend and again in the browser.

| Field | Rule |
| :--- | :--- |
| `id` | Required. `^[A-Za-z0-9][A-Za-z0-9_.:-]*$`, at most 64 characters, otherwise rejected. **Namespace it with your folder** (`my_module`, `my_module.settings`). An id already owned by another module is rejected. A module may replace its own id. |
| `title` | Required, truncated to 80 characters. |
| `subtitle` | Optional, truncated to 240 characters. Used as the description in the settings slot. |
| `icon` | `^[a-z0-9][a-z0-9-]{0,39}$`, else `plug` with a warning. The Studio draws `database` (`storage`, `folder`), `cpu` (`chip`, `brain`, `gpu`), `sparkles` (`ai`), `sliders` (`settings`), `layers`, `puzzle`; anything else is drawn as `plug`. |
| `accent` | `#rgb` or `#rrggbb`, else `#38bdf8` with a warning. |
| `slot` | `topbar`, `settings` or `inspector`; anything else rejects the extension. |
| `panel_url` | Optional sandboxed iframe panel. A relative path (`panel.html`, `./panel.html`) is resolved to `/api/custom-modules/web/<folder>/panel.html`. An absolute path must already be inside that prefix. `.`/`..` segments (also `%2e%2e`), empty segments, backslashes, control characters, any scheme and `//host` are rejected. Absolute `http(s)` URLs only with `LATENTFLOW_ALLOW_EXTERNAL_PANELS=true`. |
| `script_url` | **Deprecated and ignored by the Studio.** Validated like `panel_url` (never external). `web/index.js` is the single script entry of a module. |
| `node_types` | Inspector slot: the node types the panel attaches to (at most 64 entries of 128 characters). `"*"` matches every node. |
| `max_width` | Modal width: a number with `px`, `rem`, `em`, `vw`, `vh` or `%` (e.g. `720px`), else `1040px`. |
| `module_folder` | Set by the host to the owning module. Do not set it. |

Panels run in an **opaque origin** (`sandbox="allow-scripts allow-forms"`, no `allow-same-origin`,
`referrerPolicy="no-referrer"`). They cannot read Studio storage or call the Studio API as the
logged-in user. A panel that needs the API should be built with `web/index.js` instead. Inspector
panels receive the selected node as `?node_type=<type>&node_id=<id>`.

**Keep panels self-contained.** Requests made from the opaque origin are cross-origin to the
Studio: they carry no Studio cookie (so with `LATENTFLOW_AUTH_ENABLED=true` a request to
`/api/custom-modules/web/...` gets `401`) and get no CORS headers. Put scripts and styles inline in
the panel HTML. `<script type="module" src=...>`, `fetch()` and stylesheet or script files loaded
from the module's own `web/` folder may work with authentication off and fail on a pod with
authentication on.

---

## 7. Plugin JS API v1

`web/index.js` is an ES module. The Studio imports it after login (unless safe mode is on or the
backend's plugin API major differs from the Studio's) and calls `setup(api)`, or the default export
if there is no `setup`.

```javascript
export function setup(api) {
  api.registerTopBarAction({ id: 'my_module', label: 'My Plugin', renderModal: (el) => { /* ... */ } });
  return () => { /* teardown: undo timers, global listeners, observers */ };
}
// Alternative to returning a function: export function teardown(api) { ... }
```

- `setup` may be async. If it throws, rejects, or takes longer than **10 s**, the error is
  recorded, the module's script is marked failed, and the next module loads. What `setup`
  registered before that point stays. After a timeout the module's `api` stops accepting
  registrations (a `setup` that finishes later cannot add buttons or panels), and a teardown
  function it returns late is called at once.
- **Teardown:** the function returned by `setup` (or, if it returns none, an exported
  `teardown(api)`) is called before **Reload UI** runs `setup` again. The host itself discards the
  module's registrations, open modal and theme listeners.
- **Reload UI** (Settings → Plugins) re-fetches the module list and re-imports each `index.js` with
  a `?lf_reload=N` query, so changed JavaScript is picked up. Python changes and added or removed
  modules need a server restart.

### 7.1 The `api` object

Each module gets its own **frozen** object. Its key set is exactly:

| Member | Description |
| :--- | :--- |
| `registerTopBarAction(action)` | `{id, label, subtitle?, icon?, accent?, maxWidth?, panelUrl?, renderModal?(container, api), onClick?(api)}`. With `onClick` the click calls it; otherwise `renderModal` or `panelUrl` opens a modal. More than 3 actions collapse into one Plugins menu. Re-registering your own id (e.g. one declared in Python) merges: fields you omit, including `label`, keep their previous value. |
| `registerSettingsSection(section)` | `{id, title, description?, panelUrl?, render?(container, api)}`, shown in Settings → Plugins. |
| `registerInspectorPanel(panel)` | `{id, title?, nodeTypes, panelUrl?, render?(container, ctx, api)}`; needs `render` or `panelUrl`. `ctx` is `{nodeType, nodeId, params, onParamChange(nodeId, key, value)}`. `nodeTypes` defaults to `[]` (matches nothing); `'*'` matches every node. |
| `openModal(spec)` | `{id, title, subtitle?, icon?, accent?, maxWidth?, panelUrl?, render?(container, api)}`. |
| `closeModal()` | Closes the open modal **only if this module opened it**. |
| `fetchJson(url, init?)` | Same-origin `fetch` with the user's session. Sets `Content-Type: application/json` only when `init.body` is a string. Resolves to the parsed JSON, or `undefined` for 204/205 or an empty body. On a non-2xx status it throws an `Error` whose message is the `detail` field (stringified if not a string), else the start of the body, else `HTTP <status>`. |
| `h(tag, props?, ...children)` | Small DOM builder. `className`/`class`, `style` (object), `dataset` (object), `on<Event>` handlers, boolean properties, `value` on form fields; other props become attributes. Children may be nodes, strings, numbers, arrays; `null`/`undefined`/booleans are skipped. Errors thrown by handlers attached through `h` are caught and reported. |
| `version` | `PLUGIN_API_VERSION` of the Studio (`"1.0"`). |
| `moduleFolder` | This module's folder name. |
| `theme` | Getter returning `{id, tokens}`: `id` is `obsidian`, `midnight`, `oled` or `light`; `tokens` holds the resolved `bg`, `surface`, `border`, `text`, `muted`, `accent`, `danger`, `radius`. |
| `onThemeChange(cb)` | Calls `cb(theme)` when the theme or accent changes. Returns an unsubscribe function. |

Rules:

- Render callbacks (`renderModal`, `render`) may return a cleanup function; it runs when the panel
  unmounts. The container is emptied by the host.
- `moduleFolder` passed in any registration is ignored; the host sets the owner.
- An id owned by another module (or by a declarative spec of another module) is rejected with a
  console warning. The same module may upgrade its own id, e.g. `web/index.js` adding `renderModal`
  to the declarative button that `__init__.py` registered with the same id.
- Invalid registrations (no string id, wrong types) are dropped with a console warning; an invalid
  `accent` or `maxWidth` is ignored. `panelUrl` follows the iframe rules of
  [section 6](#6-ui-extension-spec).
- An `api` object from before a Reload UI can no longer register anything.
- The module's script entry must be its own `/api/custom-modules/web/<folder>/...` file.

---

## 8. Error isolation

- Backend: see [section 2 statuses](#module-statuses). One module's failure never stops startup or
  another module.
- Studio: `setup`, `onClick`, every render callback and its cleanup, teardown, theme callbacks and
  `h` event handlers are called through error isolation; rejected promises are caught too. The top
  bar slot, the modal body, each settings section, each module card and each inspector panel sit
  inside their own React error boundary and show a "plugin failed" notice naming the module.
- The last 10 errors per module are listed in **Settings → Plugins** under the module (this
  session only), next to backend `warnings` and the state of its `web/index.js` (active, safe mode,
  API mismatch, invalid path, failed).
- If the backend reports a plugin API major different from the Studio's, no module JavaScript is
  loaded and Settings → Plugins shows a notice.

---

## 9. Versioning and deprecation policy

- `PLUGIN_API_VERSION` (backend and frontend, kept equal) covers: the Python registration API and
  `UIExtensionSpec` fields, `[tool.latentflow]` keys, module record and payload keys, the served URL
  layout (`/api/custom-modules`, `/locales`, `/asset/<node_type>`, `/web/<folder>/<path>`), the
  JS `api` object, the slot test anchors, and the theming contract.
- **Within a major, changes are additive only.** New keys, new optional fields and new API members
  bump the minor (`1.0` → `1.1`). Existing names keep their meaning.
- **Removing or renaming anything, or changing its meaning, requires a major bump** (`2.0`) with a
  migration note in this file. Modules declaring `api_version = "1.x"` then become `incompatible`
  on the backend, and the Studio refuses to load module JavaScript across majors.
- **Deprecation:** a deprecated item keeps working for the rest of the major and is marked
  deprecated here. Currently deprecated: `script_url` (ignored by the Studio; use `web/index.js`).
- Modules should declare `api_version` so they fail closed (`incompatible`) instead of misbehaving
  on a future major.

---

## 10. Theming contract

Style module UI **only** with:

- CSS variables `--lf-plugin-bg`, `--lf-plugin-surface`, `--lf-plugin-border`, `--lf-plugin-text`,
  `--lf-plugin-muted`, `--lf-plugin-accent` (follows the user's accent colour), `--lf-plugin-danger`,
  `--lf-plugin-radius`. They are defined for every theme (obsidian, midnight, oled, light) and also
  exposed as `api.theme.tokens`.
- Classes `lf-plugin-card`, `lf-plugin-btn`, `lf-plugin-btn-primary`, `lf-plugin-input`,
  `lf-plugin-label`, `lf-plugin-muted`, `lf-plugin-code`. They are plain CSS in the `components`
  layer, so you can still override them.
- Inline styles (`h('div', { style: { gap: '8px', color: 'var(--lf-plugin-muted)' } })`) for layout.

**Raw Tailwind utility classes are unsupported.** Tailwind only generates classes it finds in core
source; `custom_modules/` is not scanned. A legacy safelist in `frontend/src/index.css` keeps the
utilities used by existing modules working, but it is not a promise and may shrink in a major.
Classes named `lf-plugin-host-*` are the Studio's own chrome and are not part of the contract.

---

## 11. Test anchors

Stable `data-*` attributes for module authors' end-to-end tests (and core tests):

- Slot roots: `data-lf-plugin-slot="topbar" | "modal" | "settings" | "inspector"`.
- Each mounted extension: `data-lf-plugin-id` and `data-lf-plugin-module`.
- Status and diagnostics: `data-lf-plugin-status`, `data-lf-plugin-safe-mode`,
  `data-lf-plugin-api-version`, `data-lf-plugin-failed`, `data-lf-plugin-runtime-errors`,
  `data-lf-plugin-api-mismatch`.

---

## 12. Author checklist

- [ ] `pyproject.toml` with `[project] name/version/description` and `[tool.latentflow]
      api_version = "1.0"` (plus `requires_latentflow` if you need a minimum LatentFlow).
- [ ] Folder name matches `^[A-Za-z0-9][A-Za-z0-9_.-]*$`.
- [ ] Every route under `/api/custom-modules/<your-module>/`; no websockets unless you authenticate
      them.
- [ ] Every UI id namespaced with your folder.
- [ ] Nothing at import time beyond registration: no downloads, network calls or subprocesses.
- [ ] Nodes and executors guarded against double registration.
- [ ] Dependencies pinned (ideally with hashes) in `requirements.txt`, mirrored in
      `[project] dependencies`; no install steps in `__init__.py`.
- [ ] UI styled with `lf-plugin-*` classes and `var(--lf-plugin-*)` only.
- [ ] `setup` returns a teardown if it starts timers, observers or global listeners; render
      callbacks return a cleanup if they subscribe to anything.
- [ ] No third-party scripts loaded from `web/index.js`; panels that need the API are written as
      `web/index.js` UI, not iframes.
- [ ] Tested with the Studio in safe mode (declarative UI still makes sense) and with **Reload UI**.
- [ ] README tells users what the module does, what it can access, and how to disable it.

---

## 13. For core contributors

The contract is enforced by tests. If one fails after your change, you are breaking community
modules: restore the old behaviour, or bump the major and document the migration here.

**Must not change without a major bump:**

- `backend/latentflow/core/custom_modules.py`: the names in `__all__`, the `UIExtensionSpec` fields,
  `RECORD_KEYS` / `PAYLOAD_KEYS` (add only), status values, the served URL layout, reserved paths,
  the meaning of the `[tool.latentflow]` keys and of the environment switches.
- `frontend/src/plugins/`: the key set of the module `api` object, the method signatures in
  `types.ts`, the exports of `PluginHost.tsx`, the safe-mode switches (`?safe_mode=1`,
  `latentflow_plugins_safe_mode`), and the `data-lf-plugin-*` anchors.
- `frontend/src/index.css`: the `PLUGIN STYLE CONTRACT` variables and classes, defined for every
  theme.
- The slot mount points: `PluginHostProvider` / `PluginModalHost` in `App.tsx`, `PluginTopBarSlot`
  in `TopBar.tsx`, `PluginInspectorSlot` in `NodeInspector.tsx`, `PluginSettingsPanel` in
  `SettingsModal.tsx`.
- `custom_modules/_example_module/`: the reference module the contract tests load. Change it only
  together with those tests.

**Tests that guard it:**

| Test | Guards |
| :--- | :--- |
| `backend/tests/test_custom_modules_contract.py` | `_example_module` loads, its route is mounted and its web entry served; frozen record, payload, UI extension and public API key sets. |
| `backend/tests/test_custom_modules_hardening.py` | Per-module isolation and rollback, router acceptance and route policy (auth-exempt paths, cross-module pattern capture, legacy and operator core overrides, sub-routers, routes added after mounting), UI ownership and validation, template and locale validation, folder names, kill switches, install handling (pip options, core constraints), static file headers and symlinks, versioning, repeated reload. |
| `backend/tests/test_custom_modules_ui.py` | The real `/api/custom-modules*` router: listing, headers, payload. |
| `frontend/src/plugins/__tests__/api-surface.test.tsx` | Frozen `api` key set, version, stale API after reload, public exports, API mismatch, safe mode, skipped statuses. |
| `frontend/src/plugins/__tests__/slots.test.tsx` | Every slot renders under its anchor; declarative iframes are sandboxed. |
| `frontend/src/plugins/__tests__/isolation.test.tsx` | Throwing or broken modules never unmount the Studio. |
| `frontend/src/plugins/__tests__/hijack.test.tsx` | Id ownership and `closeModal` scoping. |
| `frontend/src/plugins/__tests__/dropdown.test.tsx` | Top bar collapse into the Plugins menu. |
| `frontend/src/plugins/__tests__/slot-mounts.test.ts` | Core components still mount every slot. |
| `frontend/src/plugins/__tests__/style-contract.test.ts` | Style contract variables and classes in every theme; the example's classes are generated. |
| `frontend/src/plugins/__tests__/example-module.test.tsx` | The real `_example_module/web/index.js` works end to end. |

Run them with `scripts/verify_plugin_contract.sh [all|backend|frontend]` on a pod (never on the
maintainer's machine, see AGENTS.md), or let CI run
[`.github/workflows/plugin-contract.yml`](../.github/workflows/plugin-contract.yml) on pull requests
that touch these files. Frontend tests alone: `cd frontend && npm test`.
