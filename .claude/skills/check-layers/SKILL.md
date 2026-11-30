---
name: check-layers
description: Verify api/model/view+controller layer boundary compliance across the ptychodus source tree — no upward imports (api must not depend on model/view/controller; model must not depend on view/controller; the webapp and agent services must not depend on ptychodus.model, ptychodus.view or ptychodus.controller, nor on each other). Use when refactoring, before merging structural changes, or when the user asks to audit the architecture.
---

# check-layers

CLAUDE.md documents a strict three-layer separation:

- `src/ptychodus/api/` — pure domain, depends on nothing else in ptychodus.
- `src/ptychodus/model/` — application logic; depends on `api/` and `plugins/`.
- `src/ptychodus/plugins/` — discovered plugins; depends on `api/` only, never on `model/`.
- `src/ptychodus/view/` and `src/ptychodus/controller/` — GUI; may depend on `api/` and `model/`.
- `src/ptychodus/webapp/` and `src/ptychodus/agent/` — the two services; each imports only `ptychodus.api` and `ptychodus.plugins`, never `model`, `view` or `controller`, and neither imports the other.
- `src/ptychodus/cli/_stream.py`, `cli/stream.py` and `cli/import_resources.py` — model-free commands; no `model`, `view` or `controller`.

This skill greps for violations and reports file:line for anything out of place.

## Steps

Run each check. Report `OK` for each clean rule and file:line for each violation.

### 1. api/ must not import model/, view/, or controller/

```sh
grep -rn --include='*.py' -E "^(from|import)[[:space:]]+ptychodus\.(model|view|controller)" src/ptychodus/api/
```

Expected: no output.

### 2. model/ must not import view/ or controller/

```sh
grep -rn --include='*.py' -E "^(from|import)[[:space:]]+ptychodus\.(view|controller)" src/ptychodus/model/
```

Expected: no output.

### 3. api/ and model/ must not import PyQt5

PyQt5 is a view-layer concern. Its presence in api/ or model/ is a smell even if no `ptychodus.view.*` import is used.

```sh
grep -rn --include='*.py' -E "^(from|import)[[:space:]]+PyQt5" src/ptychodus/api/ src/ptychodus/model/
```

Expected: no output. If found, the code should move to `view/` or `controller/`.

### 4. plugins/ must not import model/, view/, or controller/

A plugin is loaded by `api/plugins.py`, which `model/` builds on, so an import back into `model/` inverts the layering and risks a cycle at discovery time. [tests/test_layering.py](../../../tests/test_layering.py) enforces these rules in CI, including deferred imports inside function bodies; the greps here are the quick local check.

```sh
grep -rn --include='*.py' -E "^(from|import)[[:space:]]+ptychodus\.(model|view|controller)" src/ptychodus/plugins/
grep -rn --include='*.py' -E "^from[[:space:]]+\.\.\.(model|view|controller)" src/ptychodus/plugins/
```

Expected: no output. The second form catches the relative spelling a plugin is more likely to reach for.

### 5. The services must not import model/, view/, or controller/

```sh
grep -rn --include='*.py' -E "^[[:space:]]*(from|import)[[:space:]]+ptychodus\.(model|view|controller)" src/ptychodus/webapp/ src/ptychodus/agent/
```

Expected: no output.

### 6. Neither service imports the other

```sh
grep -rn --include='*.py' -E "^[[:space:]]*(from|import)[[:space:]]+ptychodus\.agent" src/ptychodus/webapp/
grep -rn --include='*.py' -E "^[[:space:]]*(from|import)[[:space:]]+ptychodus\.webapp" src/ptychodus/agent/
```

Expected: no output.

### 7. The model-free commands must not import model/, view/, or controller/

```sh
grep -n -E "^[[:space:]]*(from|import)[[:space:]]+ptychodus\.(model|view|controller)" src/ptychodus/cli/_stream.py src/ptychodus/cli/stream.py src/ptychodus/cli/import_resources.py
```

Expected: no output.

### 8. Circular-check inside model/ (informational)

Not a hard rule, but flag any `model/<A>/` file importing from `model/<B>/` where `B` is composed *after* `A` in `ModelCore.__init__` — that's an ordering bug waiting to happen.

```sh
grep -rn --include='*.py' -E "^from[[:space:]]+ptychodus\.model\.[a-z_]+[[:space:]]+import" src/ptychodus/model/
```

Report the cross-subpackage imports and ask the user to verify the composition order in `src/ptychodus/model/core.py` still respects them.

## Reporting

- If every check is clean: report "All layer boundaries OK" and stop.
- If any check finds violations: report each violation as a bullet with `file:line` and the offending line's content. Suggest the correct home for the code (e.g. "Move `X` from `model/foo/bar.py:42` to `controller/foo/bar.py` — this uses `PyQt5.QtCore.QObject` which is view-layer").
- Do not auto-fix. Layer violations often reflect a design choice the user needs to make (e.g. move code, extract an interface into api/, invert a dependency).

## When this catches things

- After a big refactor that moves code between layers.
- After adding a new subsystem via the `add-core` skill.
- Before merging structural PRs.
- When a new contributor's first PR touches multiple layers.
