---
name: pre-release
description: Run a comprehensive pre-release verification of the ptychodus repository — API docs coverage, minimal docstring presence, reader-plugin docs, README/CLAUDE.md/pyproject.toml consistency, install-instruction freshness, Markdown hygiene, zero-warning Sphinx build, full CI gate, the web UI in a browser, entry-point smoke tests, distribution-artifact contents, and the test suite against a bare install of the built wheel. Report every finding and offer per-issue fixes. Use when the user says "pre-release check", "release audit", "before we cut a release", or "verify the repo is release-ready".
---

# pre-release

Comprehensive gate for cutting a release. Runs its verification sections in order, reports pass/fail for each, and — for every failure — proposes a specific fix and asks the user before applying it. **Never fixes silently. Never commits.**

## How to run the check

The sections split into two phases by whether they touch the environment. Run Phase A concurrently, then Phase B strictly in order. Capture pass/fail and any findings for each section. At the end, print the summary table (last section) in its numeric order regardless of execution order — it doubles as reading order. Only then walk the user through fixing failures one at a time.

### Phase A — concurrent, read-only

Sections 1, 2, 3, 4a-c, 5a-c, 5.5, and 8 are pure inspection and share nothing. Fan them out and collect the results:

```sh
d=$(mktemp -d)
run() { local n=${1}; shift; ( "$@" >"$d/$n.log" 2>&1; echo $? >"$d/$n.rc" ) & }
```

Launch each section's command with `run <section-name> <command>`, then `wait`, then read the logs. This takes about 15s against roughly 60s sequential.

### Phase B — sequential, environment-mutating

**Check the lock before syncing.** `uv.lock` is gitignored and per-developer, so nothing refreshes it for you and a stale one rewrites the environment the gate is about to test:

```sh
uv lock --check || uv lock --upgrade
uv sync --extra docs --extra gui --extra globus --extra ptychi --extra webapp --dry-run
```

`--check` answers "is this lock consistent with the manifest", not "is this lock current" — the two come apart. Plain `uv lock` is conservative and keeps any pin that still satisfies the manifest, so a lock can pass `--check` while carrying resolutions inherited from a manifest that no longer exists. Only `--upgrade` re-resolves. Measured here: after the `ptychopinn`/`ptycho-fm` path sources were dropped, a plain `uv lock` still pinned `torch 2.6.0` from the PtychoPINN era; `--upgrade` moved it to `2.14.1`.

Then read the dry-run diff. Sync for real only when it is empty or confined to the extras being added. A torch or CUDA version moving, an editable install reverting to a registry release, or packages being removed all mean the lock is stale — fix that first, because the gate would otherwise report `PASS` for an environment nobody has.

```sh
uv sync --extra docs --extra gui --extra globus --extra ptychi --extra webapp
```

`ptychi` is the CPU torch extra, which is what this audit wants: no release check needs a GPU, and the CUDA variants (`ptychi-cuda126` and friends) are mutually exclusive with it. Section 5c below validates the extras README names against `pyproject.toml`, so both lists have to move together.

If the developer deliberately runs an editable sibling checkout (pty-chi is the usual one), skip the sync entirely and pass `--no-sync` to every `uv run` below, as the `pre-push` skill does — an exact sync silently swaps that checkout for the published release.

Then run Sections 6, 7, 7.5, 9 and 10 in order. They must not overlap — with each other or with Phase A. See "Why the phases" below.

---

### Section 1 — API modules present in `docs/source/api.md`

For every `src/ptychodus/api/**/*.py` file, confirm `docs/source/api.md` contains a matching `.. automodule:: ptychodus.api.<dotted.name>` directive. The scan is recursive, so subpackage modules (`preprocess/`, `simulate/`) are covered under their dotted names. A path component starting with `_` is skipped at any depth — that covers `__init__.py`, any `_`-prefixed helper module, and any future private subpackage.

Do not enumerate with a flat `ls src/ptychodus/api/*.py`, and do not match the directive with a `[a-z_]+` character class: the former misses every subpackage module, and the latter has no `.` so `preprocess.diffraction` truncates to `preprocess`. The two errors cancel out and the section reports `PASS` while blind to an undocumented subpackage module.

```sh
uv run python -c "
import pathlib, re
root = pathlib.Path('src/ptychodus/api')
have = set()
for p in sorted(root.rglob('*.py')):
    rel = p.relative_to(root).with_suffix('')
    if any(part.startswith('_') for part in rel.parts):
        continue
    have.add('.'.join(rel.parts))
doc = set(re.findall(r'\.\. automodule:: ptychodus\.api\.([A-Za-z_][A-Za-z_0-9.]*)',
                     pathlib.Path('docs/source/api.md').read_text()))
print(f'modules={len(have)} documented={len(doc)}')
for m in sorted(have - doc):
    print(f'MISSING FROM DOCS: ptychodus.api.{m}')
for m in sorted(doc - have):
    print(f'STALE DOC ENTRY:   ptychodus.api.{m}')
print('PASS' if have == doc else 'FAIL')
"
```

`PASS` if the script prints `PASS`. `FAIL` with the list of `MISSING FROM DOCS` and `STALE DOC ENTRY` lines.

A `STALE DOC ENTRY` is a module that `api.md` documents but that no longer exists. Sphinx catches this downstream as an autodoc import failure under Section 6's `-W`, but naming it here gives a far better message. The fix is to delete the orphaned stanza from `docs/source/api.md`.

**Suggested fix per missing module**: append this stanza to `docs/source/api.md`, matching the existing pattern (title-case `##` heading, then the autodoc directive as raw reStructuredText inside an `{eval-rst}` block):

````markdown
## <Title Case Name>

```{eval-rst}
.. automodule:: ptychodus.api.<stem>
   :members:
   :undoc-members:
   :show-inheritance:
```
````

Ask the user to confirm the heading text before writing.

---

### Section 2 — Minimal docstring coverage in `src/ptychodus/api/`

For each non-private module in `src/ptychodus/api/`, subpackages included and `_`-prefixed path components skipped at any depth as in Section 1, verify:

- Module has a top-of-file docstring.
- Every top-level `class` has a docstring on its first statement.
- Every top-level `def` whose name does NOT start with `_` has a docstring on its first statement. An `@overload` signature is exempt; its implementation carries the docstring.

Run this AST scan:

```sh
uv run python -c "
import ast, pathlib
root = pathlib.Path('src/ptychodus/api')
missing = []
for p in sorted(root.rglob('*.py')):
    if any(part.startswith('_') for part in p.relative_to(root).parts):
        continue
    tree = ast.parse(p.read_text())
    if not (tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str)):
        missing.append(f'{p}:1: module docstring')
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('_'):
                continue
            if any(getattr(d, 'id', getattr(d, 'attr', None)) == 'overload' for d in getattr(node, 'decorator_list', [])):
                continue
            if not (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)):
                kind = type(node).__name__.replace('Def','').lower()
                missing.append(f'{p}:{node.lineno}: {kind} {node.name!r}')
for m in missing:
    print(m)
print(f'--- {len(missing)} missing ---')
"
```

`PASS` if 0 missing. `FAIL` otherwise, with the list of `file:line` findings.

**Suggested fix per finding**: propose a one-line docstring derived from the identifier name (e.g. for `class DiffractionPattern:` propose `"""A diffraction pattern captured by the detector."""`) and let the user accept, edit, or skip. Do not batch these — one at a time, so the user can improve the wording as you go.

---

### Section 3 — Reader plugins represented in `docs/source/readers.md`

`docs/source/readers.md` is a curated bullet list of user-facing names, not a 1:1 file mapping. Cross-check it against the plugin registry rather than against filenames: every file reader already declares a user-facing description and extension set, from which registration derives its `display_name`, and those strings are the authoritative source.

Drive the check from `PluginRegistry.load_plugins()` so it reuses the exact discovery path the application uses. This matters because `pkgutil.iter_modules` is non-recursive: it yields `aps33id_velociprobe` as a *package* and calls the `register_plugins` in its `__init__.py`. A flat `ls src/ptychodus/plugins/*.py` misses that package entirely, and a hand-maintained keyword table drifts silently as new plugins land — do not reintroduce either.

Comparison is by facility token and beamline token, in two tiers:

- **FAIL** — a token a plugin registers that `readers.md` never mentions. This is the real drift risk: a new beamline reader lands and the doc is not updated.
- **REVIEW** — a token the doc claims that no plugin display name mentions. Report-only, because the doc legitimately uses friendlier names than the plugins do. Making this a hard failure would produce false alarms.

```sh
uv run python -c "
import logging, re, pathlib

skipped = []
class _H(logging.Handler):
    def emit(self, record):
        m = record.getMessage()
        if m.startswith(('Skipping ', 'Failed to register ')):
            skipped.append(m)
_lg = logging.getLogger('ptychodus.api.plugins')
_lg.addHandler(_H())
_lg.setLevel(logging.WARNING)

from ptychodus.api.plugins import PluginRegistry
registry = PluginRegistry.load_plugins()
names = {p.display_name
         for a in vars(registry) if a.endswith('_file_readers')
         for p in getattr(registry, a)}
doc = pathlib.Path('docs/source/readers.md').read_text()

FACILITIES = ['APS', 'CNM', 'ESRF', 'LCLS', 'MAX IV', 'NSLS-II', 'SLAC', 'SLS']
BEAMLINE = re.compile(r'\b\d+-ID\b')

def tokens(text):
    found = {f for f in FACILITIES if re.search(rf'\b{re.escape(f)}\b', text)}
    return found | set(BEAMLINE.findall(text))

plug = tokens(' | '.join(names))
docs = tokens(doc)
print(f'reader plugins registered: {len(names)}; modules skipped at load: {len(skipped)}')
for m in skipped:
    print(f'  {m}')
fails = sorted(plug - docs)
for t in fails:
    print(f'FAIL   in plugins, missing from readers.md: {t}')
for t in sorted(docs - plug):
    print(f'REVIEW in readers.md, no plugin names it: {t}')
print('PASS' if not fails else 'FAIL')
"
```

Two details in that script are load-bearing:

- Facility matching uses `\b...\b`, not substring. A plain `'SLS' in text` also matches **NSLS-II**, which would silently mask a missing SLS entry.
- The script reports `modules skipped at load`. An optional-dependency plugin that fails to import registers nothing, which shrinks the plugin token set and weakens the check in the safe direction — under-reporting, never a false `FAIL`. Run the release gate in an environment with the full extras, and treat a nonzero skip count as a caveat on this section's coverage.

`PASS` if the script prints `PASS` (no `FAIL` lines). `REVIEW` lines do not fail the gate, but report them so a human can adjudicate.

**Suggested fix per finding**: propose a bullet insertion under the correct facility heading, matching the existing style (`- <Beamline name> (<abbreviation>)`). Ask the user to confirm the heading and wording — the doc uses friendly names, not filenames.

---

### Section 4 — README, CLAUDE.md, pyproject.toml consistency

**4a. Extras named in `README.md` all exist in `pyproject.toml`.**

```sh
# Extras named in install commands, both `ptychodus[a,b]` and `uv sync --extra a`.
# Anchor on `ptychodus[...]` so Markdown link labels ([Ptychodus], [uv]) don't match:
extras() { grep -hoE 'ptychodus\[[a-z0-9,-]+\]|--extra [a-z0-9-]+' "$@" \
  | sed -E 's/^ptychodus\[//; s/\]$//; s/^--extra //' | tr ',' '\n' | sort -u; }

# Extras declared in pyproject.toml:
declared() { uv run python -c "
import tomllib
with open('pyproject.toml','rb') as f:
    p = tomllib.load(f)
for k in sorted(p['project']['optional-dependencies']):
    print(k)
"; }

comm -23 <(extras README.md) <(declared)   # prints each undeclared extra
```

The character class admits digits and hyphens on purpose: with `[a-z,]+`, `ptychodus[ptychi-cuda126]` fails to match at all and the extra slips past unchecked.

`PASS` if `comm` prints nothing. `FAIL` with the extras it prints.

**Suggested fix**: either add the extra to `pyproject.toml` (rare — usually intentional) or remove/rename the extra reference in `README.md`.

**4b. The `CLAUDE.md` files and the skill files — invoke the `curate-claude-md` skill.**

That skill owns every `CLAUDE.md` check, over the root file and each package's: symbol and `Class.method` existence, dead packages, closed enumerations that lost a member, universal "each X exposes a Y" claims, embedded audit commands whose stated result has drifted, volatile phrasing, config scalars, local-artifact leakage, contradictions within and across `CLAUDE.md` and `.claude/skills/*/SKILL.md`, and the word budget.

It subsumes what used to be **4b** (every `[project.scripts]` name documented — now checked in both directions, so a command block naming a *deleted* script fails too) and **4c** (the `requires-python` claim).

`PASS` if it reports clean. Otherwise carry each of its findings into the final report table as its own row.

**Suggested fix**: take the per-finding fix the skill proposes; it asks before applying each one.

Do not re-implement these checks here. A second copy is how two documents drift into disagreeing — which is itself one of the things the skill looks for.

---

### Section 5 — Installation instructions are fresh

**5a. Dockerfile variants referenced still exist.** Every Dockerfile name mentioned in `docs/source/getting_started.md` should be a real file in `containers/`. CLAUDE.md is covered by §4b — do not scan it twice:

```sh
grep -hoE 'Dockerfile\.[a-z0-9]+' docs/source/getting_started.md | sort -u | while read f; do
    [ -f "containers/$f" ] || echo "MISSING: containers/$f"
done
```

`PASS` if empty. `FAIL` lists missing Dockerfiles.

**5b. Extras named in `docs/source/getting_started.md` install commands exist in pyproject.**

With the helpers from 4a:

```sh
comm -23 <(extras docs/source/getting_started.md) <(declared)
```

`PASS` if it prints nothing.

**5c. The `uv sync` commands in README.md use currently-supported extras.**

Covered by 4a: `extras` also reads `--extra <name>`, so README's `uv sync` lines are already in the set it checks. Report 5c with 4a's result rather than running it twice.

---

### Section 5.5 — Markdown hygiene

Docs are MyST Markdown; no reStructuredText should reappear, and every tracked `.md` must satisfy the house style codified in `CLAUDE.md`. `pymarkdown` enforces the rules it has, pinned in `[tool.pymarkdown]`; a scan enforces the rest.

```sh
# No stray reStructuredText anywhere in the repo:
git ls-files '*.rst'

# House style that pymarkdown checks:
uv run pymarkdown scan $(git ls-files '*.md')
```

The house-style scan covers what `pymarkdown` cannot. Run it from the checkout root. It reads every tracked `.md`, or only the paths given after `python -`:

```sh
uv run python - <<'EOF'
import os, re, subprocess, sys

FENCE = re.compile(r'^(\s*)(`{3,}|~{3,})\s*([^\s`]*)')
PROSE_DIRECTIVES = {'{note}', '{warning}', '{tip}', '{important}', '{caution}', '{seealso}', '{admonition}', '{attention}', '{hint}'}
SHELL_TAGS = {'bash', 'shell', 'console', 'zsh'}
LIST_ITEM = re.compile(r'^(\s*)([-*+]|\d+\.|:)(\s+)\S')
STARTS_BLOCK = re.compile(r'^\s*(#|[-*+]\s|\d+\.\s|:\s|>|\||<|\{|:\w+:)')
NOT_PROSE = re.compile(r'^\s*(#|\||<|\{|:\w+:)')
TABLE_SEP = re.compile(r'^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$')
CODE = re.compile(r'(`+).+?\1')
LINK = re.compile(r'\]\(([^)\s]+)\)')

files = sys.argv[1:] or subprocess.run(
    ['git', 'ls-files', '*.md'], capture_output=True, text=True, check=True
).stdout.split()
findings = []
for f in files:
    lines = open(f, encoding='utf-8').read().split('\n')
    start = 0
    if lines[0] == '---':
        start = lines.index('---', 1) + 1
        if not re.fullmatch(r'\.claude/skills/[^/]+/SKILL\.md', f):
            findings.append(f'{f}:1: FRONT-MATTER only skills carry front matter')
    fence = directive = None
    joinable = False
    columns = []  # content column of each open list item, outermost first
    for n, line in enumerate(lines[start:], start + 1):
        fm = FENCE.match(line)
        if fence:
            if fm and not fm.group(3) and fm.group(2)[0] == fence[0] and len(fm.group(2)) >= len(fence):
                fence = None
            continue
        stripped = line.strip()
        if not stripped:
            joinable = False
            continue
        indent = len(line) - len(line.lstrip())
        item = LIST_ITEM.match(line)
        while columns and columns[-1] > indent:
            columns.pop()
        if item:
            if indent and (not columns or indent != columns[-1]):
                findings.append(f'{f}:{n}: NESTED-INDENT list item at column {indent}')
            columns.append(len(item.group(1)) + len(item.group(2)) + len(item.group(3)))
        elif indent and (not columns or indent != columns[-1]):
            findings.append(f'{f}:{n}: NESTED-INDENT column {indent}, expected {columns[-1] if columns else 0}')
        elif not indent:
            columns = []
        if fm:
            tag = fm.group(3)
            if directive and not tag and len(fm.group(2)) >= len(directive):
                directive = None
            elif tag in PROSE_DIRECTIVES:
                directive = fm.group(2)
            else:
                fence = fm.group(2)
                if tag in SHELL_TAGS:
                    findings.append(f'{f}:{n}: FENCE-SHELL tag shell fences sh, not {tag}')
            joinable = False
            continue
        if joinable and not STARTS_BLOCK.match(line):
            findings.append(f'{f}:{n}: HARD-WRAP join with the line above')
        joinable = not NOT_PROSE.match(line)
        if re.match(r'#{4,}\s', line) and not f.startswith('docs/source/'):
            findings.append(f'{f}:{n}: HEADING-DEPTH ### is the deepest outside docs/source/')
        if stripped.startswith('|') and not stripped.endswith('|'):
            findings.append(f'{f}:{n}: TABLE-PIPES table rows start and end with |')
        if TABLE_SEP.match(stripped) and stripped != '| --- ' * stripped.count('-' * 3) + '|':
            findings.append(f'{f}:{n}: TABLE-SEP separator is | --- | per column')
        text = CODE.sub('', re.sub(r'<!--|-->', '', line))
        if re.search(r'(?<!-)--(?![-\w])', LINK.sub('', text)):
            findings.append(f'{f}:{n}: DOUBLE-HYPHEN an aside takes an em dash')
        for target in LINK.findall(text):
            path = target.split('#')[0]
            if re.match(r'[a-z][a-z0-9+.-]*:', target) or not path:
                continue
            if not os.path.exists(os.path.join(os.path.dirname(f), path)):
                findings.append(f'{f}:{n}: BROKEN-LINK {target}')
for line in findings:
    print(line)
print(f'files={len(files)} findings={len(findings)}')
print('PASS' if not findings else 'FAIL')
EOF
```

It skips front matter and fenced code, but reads the prose inside MyST admonitions (`{note}`, `{warning}` and kin). A `:` line is a MyST definition, a list item for indentation. Its rules:

| Rule | Finding |
| --- | --- |
| `FRONT-MATTER` | Front matter outside `.claude/skills/*/SKILL.md` |
| `FENCE-SHELL` | A fence tagged `bash`, `shell`, `console` or `zsh` rather than `sh` |
| `HEADING-DEPTH` | `####` or deeper outside `docs/source/` |
| `HARD-WRAP` | A line continuing the paragraph, list item or definition above it |
| `TABLE-PIPES` | A table row without both outer pipes |
| `TABLE-SEP` | A separator other than `\| --- \|` per column — no padding, no alignment colons |
| `DOUBLE-HYPHEN` | `--` as a dash outside code; a CLI flag such as `--help` is not one |
| `NESTED-INDENT` | Nested content off its parent's content column — 3 under `1.`, 2 under `-` |
| `BROKEN-LINK` | A relative link or image whose target does not exist relative to the file |

`PASS` if `git ls-files '*.rst'` prints nothing, `pymarkdown` exits 0 and the scan prints `PASS`. `FAIL` otherwise, with each finding.

Some rules take judgment and no scan checks them: `**bold**` for identifiers, paths and warnings; backticks for code; an em dash `—` for asides that a single hyphen fakes; links inline rather than reference-style; and a fence tag that matches its content (an HTTP request line is `text`, not `sh`). Read `git diff "$(git describe --tags --abbrev=0)" -- '*.md'` for these and report what you find as `REVIEW` lines, which do not fail the gate.

**Suggested fix**: for `.rst` files, convert to MyST Markdown and update every reference. For linter and scan findings, apply the rule the message names — do not widen the `[tool.pymarkdown]` config in `pyproject.toml`, or loosen the scan, to silence a real violation. Fix a `HARD-WRAP` by joining lines only, never by rewording, and confirm with `git diff -w --word-diff` that no word moved.

---

### Section 6 — Sphinx build with zero warnings

```sh
make -C docs clean
make -C docs html SPHINXOPTS="-W --keep-going"
```

The sync happens once at the top of Phase B, not here. A bare `uv sync --extra docs` at this point would uninstall `gui`, `globus`, `ptychi`, and `webapp` before Section 7 runs — see "Why the phases".

`PASS` if exit code 0. `FAIL` on any warning or error.

**Suggested fix**: hand the first warning to the user. Common causes: undocumented cross-references, autodoc import failures (usually a missing extra — retry with `uv sync --extra docs --extra ptychi --extra globus --extra gui --extra webapp` if autodoc can't import a module), duplicate labels. Not auto-fixable.

*Note*: `-W` is strict, and the prose sources are expected to build clean — treat any warning originating in `docs/source/*.md` as a regression introduced by the change under review. Warnings raised from `src/ptychodus/api/*.py` docstrings (reStructuredText syntax errors surfaced by autodoc) are a known pre-existing backlog; report the count and the first offender, but do not fold fixing them into the release gate.

---

### Section 7 — Full CI gate (chain `pre-push`)

Invoke the `pre-push` skill. Both of its tiers must be green — Tier 1 (ruff check, ruff format --check, pymarkdown) and Tier 2 (mypy, pytest). Let it run its own two-tier schedule; do not re-run its checks here.

`PASS` if `pre-push` finishes clean. `FAIL` on any failing step; hand the failure back to the user without attempting fixes here (the `pre-push` skill knows how to offer format fixes; deeper fixes belong outside the release gate).

### Section 7.5 — Web UI in a browser

`pre-push` offers this tier only for webapp diffs. A release always runs it, because the compiled UI ships in the wheel. It is also the only check of `ui/src/format.ts` against the GUI's number notation and length units: `test_format_browser.py` holds the compiled TypeScript to the same `tests/data/number_format_cases.json` that `tests/test_number_format.py` holds the Python to. Run it after Section 7, never alongside it:

```sh
uv run tsc -p src/ptychodus/webapp/ui
uv run pytest -m browser tests/webapp/browser -q
```

`uv run` puts the environment's `tsc` on `PATH`; a bare `tsc` finds it only if the shell already does. The browser tests refuse a `dist/` older than `src/`, so compile first.

`PASS` if it is green. `FAIL` on any failing test. If no browser launches — neither `google-chrome` on `PATH` nor a Chromium — install one with `uv run playwright install chromium` and run it again. If that is impossible, report `NOT RUN` with the reason. `NOT RUN` is not a pass: the gate is not clean until the tier has run or the user explicitly accepts shipping without it.

---

### Section 8 — Entry-point smoke test

For each name in `[project.scripts]`, run `uv run <script> --version`; if the command doesn't implement `--version`, fall back to `--help`. Exit 0 counts as PASS; non-zero or import error counts as FAIL.

```sh
uv run python -c "
import tomllib
with open('pyproject.toml','rb') as f:
    print('\n'.join(tomllib.load(f)['project']['scripts']))
" | xargs -P 8 -I{} sh -c '
    s=${1}
    if uv run "$s" --version >/dev/null 2>&1; then
        echo "PASS: $s"
    elif uv run "$s" --help >/dev/null 2>&1; then
        echo "PASS: $s (--help)"
    else
        echo "FAIL: $s"
    fi
' _ {}
```

`PASS` if every script exits 0. `FAIL` lists the broken entry points — usually caused by import-time errors introduced by an unrelated change.

### Section 9 — Distribution artifacts

The release artifacts are what PyPI users actually get, and nothing else in this audit inspects them. In particular the `ptychodus-webapp` web UI is compiled TypeScript that is gitignored, so it can silently go missing from a build.

First, fail if a stale `build/` tree is present — `setuptools` reuses `build/lib/`, so a leftover from an earlier build can ship outdated modules:

```sh
test -d build && echo "FAIL: stale build/ present — rm -rf build dist src/*.egg-info" || echo "PASS: no stale build/"
```

Then build both artifacts into a temp directory with the UI requirement enforced, and confirm the compiled UI landed in each. Do not build into `./dist/` — that is the maintainer's release output.

```sh
out=$(mktemp -d)
PTYCHODUS_WEBAPP_REQUIRE_UI_BUILD=1 uv build --no-sources --out-dir "$out" || echo "FAIL: uv build"
ts=$(find src/ptychodus/webapp/ui/src -name '*.ts' | wc -l)
sdist=$(tar -tzf "$out"/ptychodus-*.tar.gz | grep -c 'ui/dist/.*\.js$')
wheel=$(unzip -Z1 "$out"/ptychodus-*.whl | grep -c 'ui/dist/.*\.js$')
echo "ts=$ts sdist=$sdist wheel=$wheel"
[ "$ts" = "$sdist" ] && [ "$ts" = "$wheel" ] && echo "PASS: UI in both artifacts" || echo "FAIL: compiled UI missing or incomplete"
uvx twine check "$out"/* || echo "FAIL: twine check"
unzip -Z1 "$out"/ptychodus-*.whl | grep CLAUDE.md && echo "FAIL: CLAUDE.md in the wheel" || echo "PASS: no CLAUDE.md in the wheel"
```

`FAIL` on a count mismatch means the `sdist`/`build_py` hooks in `setup.py` did not compile the UI — check that `tsc` is on `PATH`. A `CLAUDE.md` in the wheel means `[tool.setuptools.exclude-package-data]` in `pyproject.toml` no longer excludes it, since setuptools-scm ships every tracked file inside a package. Report the temp directory path so the user can inspect the artifacts, and do not copy them into `./dist/`.

### Section 10 — Bare install

CI's test job runs `pip install . pytest` and then `pytest tests/` with **no extras**, but every developer environment, this audit's included, carries the full extras, so Section 7 cannot see a regression that only a bare install hits. The typical one is an optional dependency imported at module scope anywhere reachable from `ptychodus.model`. Measured here: `model/processing/_ptychi_sections.py` built an overlay table at import that named `ptychi.api.ForwardModels`. On a bare install, `import ptychodus.model` then raised `ModuleNotFoundError`, ten test modules failed to collect, and `ptychodus --version` crashed, while `pre-push` stayed green in every full environment.

Install the wheel Section 9 built, not the checkout: it is what PyPI users get, so this also catches a module or data file missing from the wheel, which `pip install .` from a source tree would hide. Cover CI's whole Python matrix. The three environments are independent, so run them concurrently:

```sh
wheel=$(ls "$out"/ptychodus-*.whl)
# Beside uv's cache, not in /tmp: uv then hardlinks packages instead of copying them.
bare=$(mktemp -d -p "$(dirname "$(uv cache dir)")" ptychodus-bare.XXXXXX)
for py in 3.11 3.12 3.13; do
    (
        (
            uv venv -q "$bare/$py" --python "$py" \
            && uv pip install -q --python "$bare/$py/bin/python" "$wheel" pytest pytest-xdist \
            && "$bare/$py/bin/ptychodus" --version \
            && "$bare/$py/bin/python" -m pytest tests/ -q -p no:cacheprovider -n auto --dist loadfile
        ) >"$bare/$py.log" 2>&1
        echo $? >"$bare/$py.rc"
    ) &
done
wait
for py in 3.11 3.12 3.13; do printf '%s %s\n' "$(cat "$bare/$py.rc")" "py$py"; done
```

The environments go on the filesystem holding uv's cache. There uv hardlinks the scientific stack instead of copying it, so three environments cost little disk and install in seconds. In `/tmp` each is a full copy, about half a gigabyte, and on a small tmpfs the three together fill it mid-run, losing the logs.

Run it from the checkout root, as CI does. The `src/` layout keeps the checkout's package off `sys.path`, so `import ptychodus` resolves to the installed wheel while the tests come from the working tree. `pytest-xdist` is not in CI's install and changes only speed; `-p no:cacheprovider` keeps the run from writing `.pytest_cache`.

The extras must actually be absent, or the check proves nothing. Confirm it against the 3.11 environment:

```sh
"$bare/3.11/bin/python" -c "
import importlib.util
present = [m for m in ('ptychi', 'torch', 'PyQt5', 'globus_compute_sdk', 'xraydb')
           if importlib.util.find_spec(m)]
print('FAIL: extras present: ' + ', '.join(present) if present else 'PASS: no extras')
"
```

`PASS` if every Python exits 0 and no extra is present. `FAIL` lists each failing Python with the first error in its log. A `ModuleNotFoundError` naming an optional package is the regression this section exists for. Report the temp directory so the user can read the logs; delete it once the run is clean.

**Suggested fix**: move the offending import inside the function that needs it, or behind the deferred-import pattern CLAUDE.md's Testing section describes for optional subsystems. Never install the extra into the bare environment to make the section pass.

---

## Final report

Print a summary in this exact format after all sections have run:

```text
1. API modules in docs         PASS   (<covered>/<total>)
2. Docstrings in api           PASS|FAIL   (<n> missing)
3. Reader plugins in docs      PASS|FAIL   (<n> orphans)
4. README/CLAUDE/pyproject     PASS|FAIL   (<one-line summary>)
5. Install instructions        PASS|FAIL   (<one-line summary>)
5.5 Markdown hygiene           PASS|FAIL   (<n> rst files, <n> lint findings, <n> style findings)
6. Sphinx build (zero warns)   PASS|FAIL   (first warning if any)
7. Full CI gate                PASS|FAIL
7.5 Web UI in a browser        PASS|FAIL|NOT RUN   (<passed>/<total>, or why not run)
8. Entry-point smoke tests     PASS|FAIL   (<pass>/<total>)
9. Distribution artifacts      PASS|FAIL   (ui .js sdist/wheel vs .ts count)
10. Bare install               PASS|FAIL   (<passing Pythons>/3; first error if any)
```

Then, and only then, walk through each `FAIL` and `NOT RUN` with the user: state the finding, propose the fix, ask "apply it?" per item, and Edit/Write only after they confirm.

Once the gate is clean (or the user accepts the outstanding findings), run the **Draft release notes** step below.

## Draft release notes

Advisory step, not a gate. Synthesize a bulleted draft the user pastes into `git tag -a` or the PR description — never commit, never tag, never write to a file.

**Step 1 — Read prior tags to internalize the style.** This is the single most important instruction; every release note in this repo follows the convention set by prior tags, so seeing them fresh anchors the draft:

```sh
for tag in $(git tag --sort=-creatordate | head -5); do
    echo "===== $tag ====="
    git tag -l --format='%(contents)' "$tag"
    echo
done
```

The convention you should see: title line `<Short title> (#<PR-number>)`, blank line, flat `-` bullets, one user-visible change per bullet. Past-tense or imperative voice. Backticks on paths, extras, CLI names, module names, file names. No sub-bullets. Bugfix-only tags (`v1.4.1`) legitimately have zero bullets — just the title. Big releases (`v1.4.0`, `v1.5.0`) run 20–30 bullets.

**Step 2 — Gather raw material since the previous tag:**

```sh
prev=$(git describe --tags --abbrev=0)
echo "Since $prev"
git log --oneline "$prev..HEAD"
git log "$prev..HEAD"
git diff --stat "$prev..HEAD" -- CLAUDE.md README.md docs/source/
```

The `--oneline` view gives you the merge granularity (usually one bullet per merged PR); the full log gives you the "what" behind each merge; the doc `--stat` flags the notable user-facing changes.

**Step 3 — Optionally consult Claude Code session transcripts** under `~/.claude/projects/-home-beams0-SHENKE-Ptychography-ptychodus/*.jsonl` when a commit message is thin — the *why* often lives in a conversation, not the message. Read-only; sample only when needed to explain a specific commit.

**Step 4 — Draft the bullet list applying the convention:**

- Past-tense or imperative voice, backticked identifiers, flat structure, no sub-bullets, one short line per bullet.
- **Frame every bullet in terms of value to the user** — the new capability, the fixed symptom, the new supported hardware/format, the faster or simpler workflow. Ask "what does this let the user do or stop worrying about?" and lead with that. Do not paraphrase the commit message or the file-level diff. Compare: the actual `v1.5.0` tag says *"GPU contexts are now acquired only inside reconstruction subprocesses, so the parent process no longer holds device state"* (observable behavior, with the "so that" the user cares about); a bad draft would say *"Moved GPU context acquisition into `ReconstructorLibrary._acquire_context`"* (file-level restatement of a diff).
- **Keep each bullet as terse as it can be while still conveying the value.** Target the median density of `v1.4.0` and `v1.5.0` — a phrase or a short sentence. A longer bullet is warranted only when the scope genuinely needs it (headline features spanning multiple surfaces, like the `v1.5.0` opening bullet). A bullet that reads like a full paragraph is a signal to split it or to drop the implementation detail. Do not pad with rationale that a reader can infer from the phrase itself.
- Skip release-noise commits (version bumps, formatting, typo fixes) and internal refactors the user cannot observe. A pure rename earns a bullet only when downstream code or documentation had to change. A dependency swap earns a bullet only when a downstream packager or user notices — e.g., `v1.5.0`'s *"HTTP client is `httpx` everywhere (`requests` removed)"* is worth it because transitive pins move.
- Scale total density to the release: a bugfix-only diff may warrant just the title with zero bullets.

**Step 5 — Print the draft** to the terminal inside a fenced code block so the user can copy it verbatim. Do not write it to a file, do not commit, do not `git tag`.

## Why the phases

These constraints force Phase B to be serial. Do not re-flatten the phases without addressing them:

- **`uv sync` is exact by default.** It uninstalls anything outside the extras named on that one invocation (`--inexact` opts out). A narrow `uv sync --extra docs` therefore strips `gui`, `globus`, `ptychi`, and `webapp` — which silently narrows Section 7's pytest collection and inflates Section 3's "modules skipped at load" count. That is why the sync is hoisted to the top of Phase B and names every extra at once.
- **`uv build` and `uv sync` contend on the same project lock.** Section 9 must not overlap Section 6 or the hoisted sync.
- **Section 9's stale-`build/` guard only means something if nothing else is building.** A concurrent build would create the very directory the guard is checking for.
- **Section 10 installs the wheel Section 9 builds**, so it runs after it. Its environments live in a temp directory and never touch the project's lock or `.venv`, which is why its three Pythons may run concurrently with each other, though not with Phase A.
- **The lock guard is not ceremony.** `uv.lock` is untracked, so it drifts per machine with nothing to refresh it, and `uv sync` is exact. A stale lock silently narrows or rewrites what Sections 6, 7 and 9 test, and every one of them still reports `PASS` — against an environment the developer does not have. Keep the `uv lock --check` and the `--dry-run` read ahead of the real sync.

Phase A is safe to fan out because every section in it only reads: filesystem scans, an AST walk, a plugin-registry load, and `--version`/`--help` invocations of the entry points.

One harmless overlap is left alone: Section 5.5 and Section 7's Tier 1 both run `pymarkdown scan` over the same file set, about 2.3s, kept so the two sections stay independently runnable.

## Do not

- Do not `git commit` — release commits are the user's call.
- Do not bump the version — that's a deliberate release step, not drift.
- Do not fix warnings in code you didn't write for the release — surface them and let the user decide scope.
- Do not run this skill against a dirty working tree unless the user explicitly wants to include their WIP in the audit.
