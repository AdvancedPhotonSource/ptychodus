# CLAUDE.md

## Project

Ptychodus ingests ptychography instrument data, prepares it, and reconstructs it through pluggable reconstruction libraries (pty-chi, PtychoPINN and others). It runs as a PyQt5 GUI, as headless `ptychodus-*` commands, and as a streaming processor in beamline pipelines. Python ≥3.11, `uv` preferred.

## Common Commands

```sh
uv sync --extra globus --extra gui --extra ptychi   # dev install; ptychi is CPU torch
uv sync --extra globus --extra gui --extra ptychi-cuda130  # GPU: match nvidia-smi's CUDA ceiling
uv run ptychodus                                    # GUI
uv run ptychodus-reconstruct -i <in> -o <out>       # headless — any library, over a prepared directory
uv run pytest                                       # tests
uv run pytest -m browser tests/webapp/browser       # web UI in system Chrome; tsc first
uv run ptychodus-agent serve                        # agent service (agent extra); PTYCHODUS_AGENT_*
uv run ruff check . && uv run ruff format --check . # lint + format
uv run mypy src/ptychodus scripts tests             # types (CI's targets)
```

Images: `scripts/podman/build` over [containers/](containers/), building wheels for libraries on no index from sibling checkouts; the launcher is `scripts/podman/ptychodus`. Docs: `make -C docs html`.

### Testing

Tests cover `api/`, `model/`, `view/widgets/` (where a reusable widget with its own logic belongs), the Qt-free `controller/rendering/`, [controller/parameters.py](src/ptychodus/controller/parameters.py) and [controller/processing/generated.py](src/ptychodus/controller/processing/generated.py). **Do not add tests for anything else under `view/` or `controller/`**, helper functions included. `pytest tests/` must pass on a bare `pip install .`, as CI runs it, so nothing `ptychodus.model` imports at load time may need an optional dependency — defer it, as a library does inside `_build()`. Guard a test with `pytest.importorskip`; [tests/conftest.py](tests/conftest.py) drops an extra's whole directory with `collect_ignore` (`importorskip` there errors) and imports `QApplication` only inside its `qapp` fixture.

**Web UI tests.** [tests/webapp/test_ts_route_parity.py](tests/webapp/test_ts_route_parity.py) holds every URL `webapp/ui/src/api.ts` builds to a route and its declared query parameters. [tests/webapp/browser/](tests/webapp/browser/) fails on a `webapp/ui/dist/` older than `webapp/ui/src/`; each serves a seeded storage root with [tests/webapp_ui_fixtures.py](tests/webapp_ui_fixtures.py) and ends with `ServedPage.assert_clean`.

## Architecture

### Three-layer separation: api / model / view+controller

- **`src/ptychodus/api/`** — the stateless domain layer: data structures, abstract interfaces and `PluginRegistry`. Module names follow SciPy: activity verbs for operations (`interpolate`, `preprocess/`, the gerund `processing`), plural nouns for infrastructure (`plugins`), singular nouns for domain types (`affine` is math only; the product-level correction is `product.transform_product`). It depends on nothing else in ptychodus — bar the package root's `__version__`, `PROGRAM_NAME` and `VERSION_STRING`, defined there without importing any subpackage — and holds no application state. [tests/test_layering.py](tests/test_layering.py) fails when `api/`, `plugins/` or a model-free package — the two services, the model-free commands — imports `model`, `view` or `controller`.
- **`src/ptychodus/model/`** — the GUI's application logic. Each subpackage (`diffraction/`, `product/`, `processing/` and others) exposes a `*Core` owning its settings, repositories and APIs, composed in dependency order by `model/core.py::ModelCore`; reconstruction libraries are discovered from `plugins/` instead.
- **`src/ptychodus/view/`** (widgets, no logic) and **`src/ptychodus/controller/`** mirror the model, composed by `view/core.py::ViewCore` and `controller/core.py::ControllerCore`; `ViewCore`'s toolbar order fixes the stacked-panel indexes. `controller/rendering/` is Qt-free array-to-color code that only `ControllerCore` builds. The empty `__init__.py` files of `controller/`, `controller/diffraction/` and `api/scattering/` say why, so import the composition roots from their `core` modules and scattering names from their submodule.

Headless commands build no `ModelCore`. The `ptychodus-reconstruct-<beamline>` drivers are `InstrumentProfile`s over `_reconstruct_standard.py`, but for the PEAR and batch LamNI drivers; `--prepare-only` writes the prepared directory `ptychodus-reconstruct` reconstructs with the library its options document names. The streaming processor's pvapy-free core, [cli/_stream.py](src/ptychodus/cli/_stream.py), is model-free.

### Index-based pattern/position association

Patterns and probe positions pair by **integer scan index**, never array order (`DiffractionArray.get_indexes()`, `ProbePosition.index`), through `interpolate_at_indexes` in `api/interpolate.py`: pattern indexes are authoritative, duplicate position indexes average into anchors, patterns inside the anchor range interpolate linearly, and those outside it drop, with no extrapolation. `match_at_indexes` is the exact variant for comparing position sets, leaving out an index either side lacks, never imputing it. Product writers persist position indexes (`ProductFileKeys` and `CXIFileKeys.PROBE_POSITION_INDEXES`). A reader given `line_index_stride` numbers points `line * RASTER_LINE_INDEX_STRIDE + column`, so surplus positioner points go unclaimed.

### Pixel origins

Probe arrays and detector frames share the FFT bin origin, pixel `N // 2` per axis, so `fftshift(fft(ifftshift(x)))` adds no phase ramp; probe coordinates, generators and `resolve_patch_bounds` measure from it, flips reflect about it and crops centre the beam on it. `ObjectCenter` is the world position of object pixel `(N - 1) / 2`. Libraries register positions to the probe midpoint, so each adapter converts with `axis_offset_x_px`/`axis_offset_y_px` at its boundary.

### Bragg and Laue geometry

A product is in the exit frame of its `ProductMetadata.scattering_geometry`. Lab-frame data enters a product exactly once, through `api/scattering/frame.py::resolve_exit_frame_transform`, which falls back to the identity with a warning where the exit frame is undefined. Guide: [docs/source/bragg_laue.md](docs/source/bragg_laue.md).

### Incident intensity

I0 is a property of the probe: it sets the probe photon count (`estimate_incident_beam`) and corrects the moments the defocus chain reads. An object estimate never reads the positions' I0; it divides out the per-position power the probe ensemble carries as OPR weights (`normalize_by_probe_power`, and each placement's own probe in the spectral refinement), and without OPR weights uses the data as measured, as a reconstructor library fits them. A generated object is raw; scaling it — measured transmission or `fit_object_scale` — is the caller's.

### Plugin system

`PluginRegistry.load_plugins()` calls each `ptychodus.plugins.*` module's `register_plugins(registry)`, logging and skipping a module that fails to load. **Never make plugin loading fatal.** Loading freezes registrations into read-only `PluginCatalog`s; a late `register_plugin` warns and is skipped. `ModelCore` wraps each catalog a core selects from in a `model/plugins.py::PluginChooser` **once** and shares it, since a second wrap holds an independent selection; lookup-only categories pass the catalog. Finish a self-made `PluginList` before wrapping it.

A file handler names itself: readers and writers subclass `api/files.py::FileReader[T]`/`FileWriter[T]`, which build the file filter from `get_file_description()` and dotted `get_file_extensions()`. Register a file handler with `simple_name` only; `display_name` is for other plugins. A class serving several instruments takes its description as a constructor argument.

### Settings & observers

Each `*Core` creates typed `model/parameters.py::Parameter[T]`s in a `settings_registry.create_group(name)`, serialized as INI; react through `Observer`/`Observable`, never by polling. `PluginChooserParameter` bridges a settings string to a chooser; the reconstructor selection is a library, then an algorithm within it. A new `*Core` writes a hand-written `*Settings` class. A pydantic declaration ptychodus owns goes through `model/declared.py`'s `describe()`, `declare_in()` and `restore()`, with bounds, choices and text on each `Field` and keys spelled from field names. One it does not own (pty-chi) is projected by `model/processing/flatten.py` with a per-library table. Both reach the GUI and the reconstruct path through `ProcessingParameterStore`. Every parameter states its bounds where declared; `controller/parameters.py` raises on a missing one and infers signedness from the minimum.

### Standard HDF5 layout (external interface — change carefully)

`api/io.py::StandardFileLayout` is the contract for the reconstruct, train and enhance commands and remote workflows: `diffraction.h5`, `product.h5`, `fluorescence.h5`, a `model` stem, and per action an options document, naming the library and algorithm it configures beside their options ([api/options.py](src/ptychodus/api/options.py)), and a log, appended to and never replaced, plus an `images` directory of `CheckpointImage` PNG previews named by `CheckpointImage.checkpoint_path`. Input versus output is the containing directory. Build paths with its `path`, `checkpoint_path` and `rank_path` helpers. Key names external consumers rely on live in `DiffractionFileKeys`, `ProductFileKeys` and, with the CXI format in `api/cxi.py`, `CXIFileKeys`; readers detect a `CXIVariant`.

`api/storage.py` is the storage-root contract: `<root>/<kind>/<uuid>/` folders, each a `manifest.json` and the file it names, linked by `derived_from`. A resource is published by its manifest, written last and atomically after its `fsync`ed files, so a folder without one is no resource; the chainable `save_*_resource` savers each publish once and return the uuid the next takes. A processing run's resource carries a `RunRecord` as `run`, published by `start_run` and advanced by `commit_checkpoint` and `finish_run`; imported data has none. `ptychodus-reconstruct --product <uuid>` writes a run resource. Resources are named by uuid alone, and a reader never assumes a file name: `resolve_resource_file` and `resolve_storage_inputs` follow the manifest.

### Reconstructor libraries

A library subclasses the `*ReconstructorLibrary` base in [api/reconstruct.py](src/ptychodus/api/reconstruct.py), passes `requires=` and implements `_build()`. The base owns availability and its logging, so a library never imports its dependency at module scope, and the surface is stable whether or not it is installed. A library is named where it registers. Reconstructors yield a `ReconstructOutput` per iteration.

**Process isolation is the application's.** A reconstructor or enhancer is a plain picklable object whose `reconstruct`, `train` or `enhance` is a generator that leaves `self` unchanged and imports its framework inside. The GUI runs it through `api/spawn.py::iterate_in_subprocess`, so the GUI process never holds a GPU context; the CLIs call it in-process. Training reports the trained model it wrote in `TrainOutput.trained_model`, and the caller loads it. A declared options model must survive an options document and pickling, forbidding undeclared fields ([tests/test_options_round_trip.py](tests/test_options_round_trip.py)).

**A library reconciles conventions at its boundary.** A probe is in photons per pixel (`sum|P|^2` photons per exposure) and positions are in meters; a library that converts on the way in applies the inverse to every yielded output.

### Remote compute

`model/globus/` and `model/genesis/` are optional but always constructed. Neither runs the application remotely: they stage a `StandardFileLayout` directory, and the remote side runs `ptychodus-reconstruct` or `ptychodus-train`.

### Services

`ptychodus-webapp` ([src/ptychodus/webapp/](src/ptychodus/webapp/)) and `ptychodus-agent` ([src/ptychodus/agent/](src/ptychodus/agent/)) each import only `ptychodus.api` and `ptychodus.plugins`, never each other, and nothing imports them. Each package's `CLAUDE.md` holds its guidance.

## Conventions

- Keep unit suffixes on physical quantities (`probe_energy_eV`) with `# noqa: N8xx`, never renaming.
- **Angles and π.** A geometric angle is `_deg`, a phase `_rad`; nothing is stored in turns. π is `PI`, `TWO_PI` or `TWO_PI_J` from [api/constants.py](src/ptychodus/api/constants.py); convert with `math.radians` or `numpy.deg2rad` (TID251 bans the rest).
- Type hints are mandatory; don't widen `pyproject.toml`'s ignored-stubs list. HTTP is `httpx`, never `requests`.
- `ModelCore.is_developer_mode_enabled` (log level ≤ DEBUG) gates some GUI features.
- **No hand-rolled pickling.** An object crosses a process boundary as itself on [api/spawn.py](src/ptychodus/api/spawn.py)'s `SimpleQueue`, never as `pickle.dumps` bytes. Persisted data never pickles: `allow_pickle=False`, `weights_only=True`.
- Prefer affirmative conditionals when both branches do work; guard clauses are fine.
- **No forward references in comments.** Say what the code guarantees, never who calls it — in `api/`, naming a `model/` or `cli/` symbol inverts the layering.
- **Array annotations name a dtype**: an [api/typing.py](src/ptychodus/api/typing.py) alias, a bound `TypeVar` when dtype-preserving, `AnyArrayType` when none is promised; abstract scalars bare (`numpy.floating`). [tests/test_api_array_annotations.py](tests/test_api_array_annotations.py) enforces it in `api/`.
- **numpy → Python scalar in `api/`** only at a Python-typed return or dataclass field, with `float()` and kin, never `.item()`.
- **Underscore names in `api/`.** Public iff used outside `api/` or in `__all__`; never import another module's `_` name — move the logic to the shared base. Audit: `rg -Un --pcre2 'from ptychodus\.api\.[\w.]+ import (\([^)]*\b_|_)' src/ scripts/`.
- **Pipeline steps declare their dtype effect**: a widening `DiffractionPrepStep` overrides `apply_to_dtype` and produces it; buffers size by `compute_assembled_dtype`.
- **Tunables are keyword-only arguments** with documented defaults — could a caller want another value? Private module constants only for what callers must not vary.
- **A private constant lives in the narrowest scope that reads it**, except the `*_ENTRY` strings [tests/test_subprocess_entry_points.py](tests/test_subprocess_entry_points.py) scans for.
- **Classmethods vs free functions in `api/`.** Alt-constructors are `from_X`/`create_X` classmethods; no `@staticmethod`; per-object analyzers are free `compute_*`/`estimate_*` functions.
- **No nested function definitions.** Lift a helper to module scope or a class (a `LinearOperator` subclass, not a `matvec` closure), binding with `functools.partial`; framework-registered functions, stateful library callbacks and tests are exempt.
- **The web UI ships compiled.** [setup.py](setup.py) compiles the gitignored `webapp/ui/dist/` from both `sdist` and `build_py`; `PTYCHODUS_WEBAPP_REQUIRE_UI_BUILD=1` makes a missing `tsc` fatal.
- **`cli/` versus `scripts/`.** A console command goes in `src/ptychodus/cli/` (the services keep `cli.py` in their package); checkout tooling goes in unpackaged `scripts/`. A command may import its own extra at module scope; `cli/__init__.py`, `_reconstruct_common.py` and bare-install commands import none ([tests/test_cli_entry_points.py](tests/test_cli_entry_points.py)). Rename a plugin and its drivers together, mapping a new name-bearing field in its `_CATALOGS` ([tests/test_cli_plugin_names.py](tests/test_cli_plugin_names.py)).
- **PyTorch comes from a pinned index, chosen by extra** (`ptychi` CPU, `ptychi-cuda*`), which only uv honors; a build newer than the driver's CUDA runs on the CPU, which `ptychodus-system-check --require-cuda` gates.
- **All documentation is Markdown** (MyST, no `.rst`): directives are MyST fences (` ```{note} `), autodoc stays inside ` ```{eval-rst} `. It is checked by `pymarkdown` and the pre-release house-style scan: **no hard wrapping**, `sh` fences, relative links, `**bold**` for identifiers and paths, em dash for asides.

### Terminology

One term per concept, everywhere. Code renames freely to these terms, with no aliases; a data format — HDF5, CXI and manifest keys, file names, INI and YAML keys — changes only by explicit decision.

- **Probe positions** — not scan positions, points, path or trajectory. A **scan** is one acquisition. The **probe photon count** is photons per exposure only.
- **Diffraction patterns**; a **frame** is a raw readout or a coordinate frame. **Indexes** — **indices** only for numpy.
- **Probe**; **illumination** only for the summed intensity map; **beam** the incident beam.
- **Exit-wave propagation** — **Fraunhofer**, **Fresnel transform** or **angular spectrum**, declared on the product; **far field** and **near field** name regimes (near field is the angular spectrum), never a stored flag. The **sampling number** is the extent times one detector pixel's Fresnel number at the declared distance — not the full-aperture **Fresnel number**.
- **Object**, the **sample** it describes — not specimen. **Product** — not result or output; **reconstruction** is the process.
- **Initial guess**, **warm start**, **cold start**, **generator**; a GUI **source** is always qualified — not starting guess, initialization or user-facing builder (the `*Builder` classes are internal).
- **I0** (**calibrated** in photons) and **detector sum** — not monitor, measured, totals or total counts.
- **Library**, **algorithm**, **reconstructor** — not backend, engine or trainer.
- **Options**, **parameters**, **settings**, **configuration**.
- **Action**, **run**, **command**, **job**, **task**, **process**; a **turn** is never a run.
- **Progress**; **checkpoint**, not snapshot. **Model** is always qualified. **Device**, not accelerator.
- **Fluorescence**; **XRF** only where a name has it. An **element map** is one element's channel; an **enhancer** turns a **measured** dataset into an **enhanced** one — not enhancement strategy.
- **Webapp**, **web UI**, **storage root**, **resource** of a **kind**, **metadata cache** — not store, artifact or catalog. **Dataset** names only `DiffractionDataset` and `FluorescenceDataset`. **GUI**, not desktop app.
- Kept data-format names override these: `probe_photon_counts`, `TotalCounts*`, `Builder`, `total_counts_lower_bound`.

## Repository

CI targets `main`; local dev branches (e.g. `amsc`, `webservice`) are active — confirm the intended target before opening PRs.

**Never commit without being asked.** Finish the work, run the gate, and leave the changes in the working tree — staged if asked, unstaged otherwise. Neither an approved plan that describes commits, nor a clean gate, nor a long task with natural checkpoints is permission to write history; say what is ready and let the commit be a separate instruction. The same goes, more so, for `git push`, `git commit --amend`, `git reset`, force-pushing, and opening or updating PRs.
