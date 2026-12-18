# Installation Instructions

## Python Package Index (PyPI)

To install ptychodus with the most common optional dependencies:

```sh
$ python -m pip install ptychodus[globus,gui,ptychi]
```

## uv

[uv](https://docs.astral.sh/uv/) is a fast Python package and project manager.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).

2. Install ptychodus with the most common optional dependencies:

   ```sh
   $ uv tool install ptychodus[globus,gui,ptychi]
   ```

3. Launch ptychodus:

   ```sh
   $ ptychodus
   ```

   ```{note}
   The `ptychi` extra installs a **CPU** build of PyTorch. For GPU reconstruction, replace it with the extra matching the CUDA ceiling your driver reports on the `nvidia-smi` banner line — `ptychi-cuda126`, `ptychi-cuda130` or `ptychi-cuda132`. These mirror the CUDA versions the container variants are built for, and they are mutually exclusive. PyTorch's CUDA 13 builds carry no kernels for GPUs older than Turing, so a Pascal or Volta GPU (a V100, for example) takes `ptychi-cuda126` whatever its driver reports.

   A PyTorch build newer than the driver's ceiling is not rescued by minor version compatibility: `torch.cuda.is_available()` comes back false and reconstruction silently runs on the CPU. Run `ptychodus-system-check` to see the driver ceiling, the PyTorch build and whether the two agree, or `ptychodus-system-check --require-cuda` to make a mismatch a non-zero exit.

   Any of these extras also makes the `ptychodus-torch` library's spectral object refinement available.

   The pinning lives in `[tool.uv.sources]`, which only uv reads. `pip install ptychodus[ptychi-cuda126]` installs whatever PyTorch PyPI serves — with pip, select the build yourself with `--index-url https://download.pytorch.org/whl/cu126`.
   ```

4. To upgrade ptychodus, use uv tool upgrade:

   ```sh
   $ uv tool upgrade ptychodus[globus,gui,ptychi]
   ```

## Conda-Forge

1. Install [miniforge](https://github.com/conda-forge/miniforge).

2. Create the `ptychodus` environment

   - To install `ptychodus` with the GUI and all optional packages:

     ```sh
     $ conda create -n ptychodus ptychodus-all
     ```

   - To install `ptychodus` with the GUI and no optional packages:

     ```sh
     $ conda create -n ptychodus ptychodus
     ```

   - To install `ptychodus` without the GUI or optional packages:

     ```sh
     $ conda create -n ptychodus ptychodus-core
     ```

3. Activate the `ptychodus` environment

   ```sh
   $ conda activate ptychodus
   $ ptychodus
   ```

## Container image variants

The repository ships one release Dockerfile per GPU family under `containers/`, plus a developer image. Pick the variant that matches your hardware and select an explicit file with `-f`:

| Dockerfile | Use it for | Compute device and torch |
| --- | --- | --- |
| `containers/Dockerfile.cpu` | CPU-only hosts; GUI and every reconstruction library the image carries | CPU; torch from the PyTorch CPU index |
| `containers/Dockerfile.cuda` | NVIDIA GPUs (e.g. ALCF Polaris, NERSC Perlmutter); GUI and the same libraries as the CPU image | CUDA; the `pytorch/pytorch` base image's torch, CUDA minor version a build ARG |
| `containers/Dockerfile.rocm` | AMD GPUs (e.g. OLCF Frontier); headless, pty-chi only | ROCm; the `rocm/pytorch` base image's torch |
| `containers/Dockerfile.xpu` | Intel XPU (e.g. ALCF Aurora); headless, pty-chi only | XPU; the `intel/intel-extension-for-pytorch` base image's torch |
| `containers/Dockerfile.dev` | the developer image: ptychodus installed from the checkout, which the VS Code Dev Container builds | CPU, as `Dockerfile.cpu` |
| `containers/Dockerfile.dectris` | Ubuntu 24.04 + PtychoPINN alongside ptychi, for Dectris detector workstations; installs an unpinned ptychodus and is outside `scripts/podman/build` | the CUDA torch PyPI serves |

The release images install a released ptychodus from PyPI: the version named by the `PTYCHODUS_VERSION` build arg, or the latest release when it is unset. An unpinned build reuses its cached layer after a new release, so pin the version or pass `--no-cache`. Each GPU image keeps its base image's GPU build of torch: the install pins the torch already in the image, so no dependency can make pip replace it with PyPI's generic build.

The CPU, CUDA and developer images carry the GUI and the reconstruction libraries — pty-chi, cdtools, PtychoPINN and PtychoFM. PtychoPINN and PtychoFM are published on no package index, so [scripts/podman/build](../../scripts/podman/build) builds their wheels from sibling checkouts (`PTYCHOPINN_SRC`, `PTYCHO_FM_SRC`, defaulting to `../PtychoPINN` and `../ptycho-fm`) and stages them in the build context; a plain `podman build` leaves both out. The ROCm and XPU images are for batch and HPC use, with pty-chi as their only reconstruction library and no GUI.

The files default to recent versions and expose `--build-arg` knobs to switch:

- `containers/Dockerfile.cpu` and `containers/Dockerfile.dev`: `PYTORCH_VERSION` (default `2.14.1`), installed from the PyTorch CPU index.
- `containers/Dockerfile.cuda`: `CUDA_VERSION` (default `13.0`), `PYTORCH_VERSION` (default `2.14.1`), `CUDNN_VERSION`. The base image is `pytorch/pytorch:${PYTORCH_VERSION}-cuda${CUDA_VERSION}-cudnn${CUDNN_VERSION}-devel`; override any args if a given combination isn't published upstream. That base image's `python3` is the distro-managed system Python, so ptychodus is installed into a `--system-site-packages` venv at **`/opt/venv`** which reuses the CUDA-matched torch the base image already ships.
- `containers/Dockerfile.rocm`: `ROCM_VERSION` (default `7.0.2`, matching OLCF Frontier's default ROCm module), `UBUNTU_VERSION`, `PYTHON_VERSION`, `PYTORCH_VERSION` (default `2.9.1`, the newest `rocm/pytorch` publishes for that ROCm). Base image is `rocm/pytorch:rocm${ROCM_VERSION}_ubuntu${UBUNTU_VERSION}_py${PYTHON_VERSION}_pytorch_release_${PYTORCH_VERSION}`; it already provides a venv at `/opt/venv` holding the ROCm-built torch, and ptychodus installs into it.
- `containers/Dockerfile.xpu`: `BASE_TAG` (default `2.8.10-xpu`). Base image is `intel/intel-extension-for-pytorch:${BASE_TAG}`, which ships torch and `intel_extension_for_pytorch` built for XPU; pin to a dated tag for reproducibility.
- Every release Dockerfile: `PTYCHODUS_VERSION`, the release to install (default: the latest). In `containers/Dockerfile.dev` it is instead the version reported for the checkout (default `0+dev`).
- Every Dockerfile, the CPU, developer and Dectris ones included: `BASE_REGISTRY` (default `docker.io`) supplies the registry the base image is pulled from. Pinning it keeps a build resolving the same way on any host rather than through whatever unqualified-search list `registries.conf` happens to carry — under podman's `short-name-mode = "enforcing"` an unqualified name that is not already in local storage prompts for a registry, which fails outright with no TTY, as in a script or CI job. Point it at a mirror for an air-gapped or proxied site; [scripts/podman/build](../../scripts/podman/build) forwards an environment variable of the same name.

The CUDA variants built by [scripts/podman/build](../../scripts/podman/build) differ in the driver they need and in the GPUs their PyTorch build carries kernels for:

| Variant | `nvidia-smi` CUDA ceiling | GPU architectures |
| --- | --- | --- |
| `cuda12.6` | 12.6 or newer | Maxwell through Hopper (`sm_50`–`sm_90`) |
| `cuda13.0` | 13.0 or newer | Turing through Blackwell (`sm_75`–`sm_120`) |
| `cuda13.2` | 13.2 or newer | Turing through Blackwell (`sm_75`–`sm_120`) |

Take the newest variant the driver allows, unless the GPU predates Turing — a V100 or a Pascal card — which needs `cuda12.6` whatever the driver reports. A Blackwell GPU needs a CUDA 13 driver.

## Podman

The repository ships [scripts/podman/build](../../scripts/podman/build), a helper that builds every release variant in one shot. It reads the latest ptychodus release from PyPI, or takes `PTYCHODUS_VERSION`, and passes that version to each image, so the tag names exactly the release the image installs. The developer image, variant `dev`, is built only when named; it is tagged with the checkout's PEP 440 version (from `setuptools_scm`) and ignores `PTYCHODUS_VERSION`, so current code is never tagged as an old release. Tags follow the pytorch/pytorch shape: `ptychodus:<version>-<variant>`, where `<variant>` is `cpu`, `cuda12.6`, `cuda13.0`, `cuda13.2`, `rocm7.0.2`, `xpu`, or `dev`. OCI tags accept only `[A-Za-z0-9._-]`, so any character outside that set is replaced with `_` in the tag — a dev checkout's `1.5.2.dev14+g79157a2b2` tags as `1.5.2.dev14_g79157a2b2` while the image itself still reports the true PEP 440 version. The launcher applies the same substitution to `PTYCHODUS_VERSION`, so either spelling pins the same image.

```sh
$ scripts/podman/build                       # cpu + cuda12.6/13.0/13.2 + rocm7.0.2 + xpu
$ scripts/podman/build cpu cuda13.0          # subset
$ PTYCHODUS_VERSION=1.8.0 scripts/podman/build cuda13.0    # explicit release → ptychodus:1.8.0-cuda13.0
$ scripts/podman/build dev                   # developer image from this checkout
$ CONTAINER_ENGINE=docker scripts/podman/build cpu         # use docker instead
```

Dectris and any CUDA/PyTorch pair not in the matrix above are outside the helper. Invoke the engine directly and pick your own tag. The release images need only `containers/` as their build context; a direct build leaves out PtychoPINN and PtychoFM unless their wheels are staged in `containers/wheels/`:

```sh
$ podman build -f containers/Dockerfile.dectris -t ptychodus:dectris containers/
$ podman build --build-arg PTYCHODUS_VERSION=1.8.0 --build-arg CUDA_VERSION=13.4 \
    --build-arg PYTORCH_VERSION=2.15.0 -f containers/Dockerfile.cuda -t ptychodus:1.8.0-cuda13.4 containers/
```

Run container

```{note}
GPU access requires CDI (Container Device Interface) to be configured on the host. Run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` once before using `--device nvidia.com/gpu=all`.
```

```sh
$ xhost +local:podman
$ podman run -it --rm --env DISPLAY --security-opt label=type:container_runtime_t --network host \
    --device nvidia.com/gpu=all ptychodus:1.8.0-cuda13.0
$ xhost -local:podman
```

## Docker

Build Docker image with the helper (works with either engine):

```sh
$ CONTAINER_ENGINE=docker scripts/podman/build cuda13.0
```

or directly:

```sh
$ docker build --build-arg PTYCHODUS_VERSION=1.8.0 -f containers/Dockerfile.cuda -t ptychodus:1.8.0-cuda13.0 containers/
```

Run container

```{note}
GPU access requires [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) to be installed on the host before using `--gpus all`.
```

```sh
$ xhost +local:docker
$ docker run -it --rm  -e "DISPLAY=$DISPLAY" -v "$HOME/.Xauthority:/root/.Xauthority:ro" --network host \
      --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 ptychodus:1.8.0-cuda13.0
$ xhost -local:docker
```

## Apptainer / Singularity

The images above are OCI-compliant and can be converted to SIF for HPC sites (NERSC, OLCF, ALCF) that prefer Apptainer. Choose the variant by the driver on the system that will *run* the SIF, not the one that builds it: ALCF Polaris, whose A100s run under a CUDA 13.0 driver since its August 2026 upgrade, takes `cuda13.0`. Its [system updates page](https://docs.alcf.anl.gov/polaris/system-updates/) records driver changes.

Apptainer has no source for podman's storage, so save a podman image to an archive first and build from that. `podman save` stages the image in `/var/tmp` on the way, as a build does, so where `/var` is small set `TMPDIR` to a large filesystem for the save. Docker's daemon can be read directly:

```sh
$ podman save -o ptychodus-1.8.0-cuda13.0.tar ptychodus:1.8.0-cuda13.0        # built with podman
$ apptainer build ptychodus-1.8.0-cuda13.0.sif docker-archive:ptychodus-1.8.0-cuda13.0.tar
$ apptainer build ptychodus-1.8.0-cuda13.0.sif docker-daemon:ptychodus:1.8.0-cuda13.0  # built with docker
```

If the image lives in a registry, pull directly with `docker://` instead.

A host without Apptainer can run the same build inside the official Apptainer image. Pin its tag to the Apptainer release of the system that will run the SIF — `1.4.1` on Polaris. `APPTAINER_TMPDIR` must exist before the build starts:

```sh
$ mkdir -p tmp
$ podman run --rm -v "$PWD:/work" -e APPTAINER_TMPDIR=/work/tmp -e APPTAINER_CACHEDIR=/work/cache \
    ghcr.io/apptainer/apptainer:1.4.1 \
    apptainer build /work/ptychodus-1.8.0-cuda13.0.sif docker-archive:/work/ptychodus-1.8.0-cuda13.0.tar
```

Converting an existing image needs neither `--fakeroot` nor a privileged container. Running the SIF on Polaris follows ALCF's [container instructions](https://docs.alcf.anl.gov/polaris/containers/containers/) — a compute node, `--fakeroot`, and `--nv` for the GPUs; **scripts/genesis/README.md** in the repository collects the Polaris specifics.

## Wrapper Script (Beamline Workstations)

The repository ships `scripts/podman/ptychodus`, a small bash wrapper that makes the containerized application behave like a native `ptychodus` command. It auto-selects the image variant for the host's GPU — on NVIDIA hosts including the CUDA version, matched to what the installed driver supports — forwards X11 to the user's desktop, bind-mounts `$HOME`, `$PWD`, and the beamline data roots (`/local`, `/gdata`) into the container, and runs rootless so that files written to those mounts are owned by the invoking user. All command line arguments are passed through to `ptychodus` unchanged.

### Prerequisites

The wrapper assumes facility IT has already provisioned the host:

- Rootless podman is installed and works for the beamline account (`podman info` succeeds without `sudo`). The wrapper itself does **not** install podman.
- For NVIDIA hosts, `/etc/cdi/nvidia.yaml` exists (generated by `nvidia-ctk cdi generate` — a one-time root step; see the note above).
- For AMD hosts, the beamline account is a member of the `video` and `render` groups.
- The image variant for the host's GPU has been built into the user's rootless podman storage using the build commands in the **Podman** section above. No root is required for `podman build`. On NVIDIA hosts at least one `cuda<X.Y>` variant no newer than the driver's CUDA ceiling must exist — `nvidia-smi` reports that ceiling on its banner line, and the wrapper refuses to launch rather than start a GPU-less run if every built variant is newer.

### Install (userspace, no sudo)

Run from the repository root as the beamline account:

```sh
$ install -Dm 0755 scripts/podman/ptychodus ~/.local/bin/ptychodus
$ which ptychodus            # should print ~/.local/bin/ptychodus
```

If `which` resolves to a conda environment's launcher instead (for example `~/miniconda3/envs/ptychodus/bin/ptychodus`), prepend `~/.local/bin` to `PATH` in the account's shell rc:

```sh
$ export PATH="$HOME/.local/bin:$PATH"
```

For a site-wide install, copy the script to any directory the shared beamline account can write to (for example `/opt/beamline/bin` if pre-provisioned by IT) and have each user's `PATH` include it. The wrapper does not care about its install location.

Sanity check:

```sh
$ ptychodus --version
```

`stderr` will show a one-line notice such as `ptychodus: using image localhost/ptychodus:1.8.0-cuda13.0 (detected: nvidia, driver CUDA 13.0)` — the wrapper reads the driver's CUDA ceiling from `nvidia-smi`, takes the `ptychodus:*-cuda<X.Y>` tags present in local podman storage that the ceiling allows as the candidates, and launches the newest ptychodus version among them in the newest CUDA variant built for it. `stdout` prints the version reported by the in-container `ptychodus`.

### Usage

```sh
$ ptychodus                                          # GUI, auto-detect GPU
$ ptychodus -s settings.ini                          # GUI with settings
$ ptychodus reconstruct -i ./prepared -o ./output    # headless ptychodus-reconstruct
$ ptychodus reconstruct-2ide --diffraction-file ...  # any ptychodus-* command, prefix optional
$ PTYCHODUS_VERSION=1.8.0 ptychodus                  # pin the version, keep GPU detection
$ PTYCHODUS_IMAGE=ptychodus:1.8.0-cpu ptychodus      # force a specific image
$ PTYCHODUS_QUIET=1 ptychodus -v                     # silent, version only
```

A first argument naming a `ptychodus-*` console script, whole or without its `ptychodus-` prefix, runs that command headless instead of the GUI. On AMD and Intel hosts the wrapper selects the ROCm or XPU image, which has no GUI, so only those commands work there.

File paths passed via `-i`, `-o`, `-s`, or as positional arguments resolve naturally as long as they live under `$HOME`, the current directory, or one of the auto-mounted beamline roots (`/local`, `/gdata`).

### Environment overrides

| Variable | Effect |
| --- | --- |
| `PTYCHODUS_IMAGE` | Skip GPU auto-detection; use this image tag verbatim. Wins over `PTYCHODUS_VERSION`. |
| `PTYCHODUS_VERSION` | Pin the ptychodus version, keeping GPU and CUDA detection. Matched exactly against the version part of the tag. |
| `PTYCHODUS_QUIET` | Suppress the stderr "using image" notice. |

The `VARIANT_FOR` map (which variant suffix pairs with each detected GPU family) and the `BEAMLINE_MOUNTS` list live near the top of `scripts/podman/ptychodus` and can be edited in place to change the default ROCm version per site or to add mount points (for example `/data`, `/nsls2`). The wrapper joins the suffix to the newest matching `ptychodus:*-<suffix>` image at runtime, so a rebuild does not require editing the script. "Newest" is PEP 440 order rather than plain string order: `1.5.10` outranks `1.5.9`, and a pre-release tag sorts *below* the release it precedes, so a stale `1.5.2.dev14_g79157a2b2` image does not shadow `1.5.2`. Set `PTYCHODUS_VERSION` to pin a different one; GPU and CUDA detection still run, and the CUDA candidates are narrowed to the variants that version was built for.

The NVIDIA row is different: it is only the **fallback** used when `nvidia-smi` does not report a CUDA version. Normally the CUDA variant is sensed at launch — the candidates are the `ptychodus:*-cuda<X.Y>` tags in podman storage no newer than the driver's ceiling, and the newest ptychodus version among them wins, in the newest CUDA variant built for it. The ptychodus version ranks first, so a release that dropped a CUDA variant is not shadowed by an older one that has it: on a CUDA 12.8 driver, `1.8.0-cuda12.6` wins over `1.7.0-cuda12.8`. A CUDA major version bump is not covered by minor version compatibility, so a `cuda13.x` image on a CUDA 12.x driver leaves `torch.cuda.is_available()` `False`; sensing the version is what keeps that from turning into a silently CPU-speed reconstruction. Building a new CUDA variant with `scripts/podman/build` is enough to make it selectable — there is no list in the wrapper to keep in sync.

### Troubleshooting

- **"no ptychodus:\*-\<suffix\> image found in rootless podman storage"** — run the `scripts/podman/build` invocation printed in the error.
- **"cannot open display"** — confirm `$DISPLAY` is set in the shell, then run `xhost +local:` once per X session. Wayland desktops work via XWayland as long as `$DISPLAY` is set (the default on GNOME and KDE).
- **"podman: command not found"** — ask facility IT to install rootless podman.
- **"host NVIDIA driver supports CUDA \<= \<X.Y\>, but every ptychodus CUDA image in podman storage is newer"** — the driver predates every CUDA variant that has been built. Build one no newer than the reported ceiling, choosing it from the matrix at the top of `scripts/podman/build`, or upgrade the driver.
- **"PyQt5 not found."** — the selected image is headless, as the ROCm and XPU images are. Run a `-b` batch invocation, or use the CPU image for the GUI with `PTYCHODUS_IMAGE=ptychodus:1.8.0-cpu`.
- **"no kernel image is available for execution on the device"** — the wrapper matches the image to the driver, not to the GPU, so a pre-Turing GPU on a CUDA 13 driver gets an image without kernels for it. Pin `PTYCHODUS_IMAGE=ptychodus:1.8.0-cuda12.6`.
- **Wrong GPU family or CUDA version detected** — override with `PTYCHODUS_IMAGE=ptychodus:1.8.0-cpu` (or any other versioned tag).
- **Wrong ptychodus version picked, or you want an older release** — set `PTYCHODUS_VERSION=1.8.0`. Use it rather than `PTYCHODUS_IMAGE` whenever the variant is not the thing you are changing: the pin keeps GPU and CUDA detection, while `PTYCHODUS_IMAGE` skips both and makes you name the variant yourself.
- **"no ptychodus:\<version\>-\<suffix\> image found"** — that version/variant pairing was never built. The message lists the versions built for that variant and the variants built for that version; build the missing one with `PTYCHODUS_VERSION=<version> scripts/podman/build <variant>`, which installs exactly that release from PyPI, or drop the pin.
- **Files written by the container are owned by root** — rootless `--userns=keep-id` is not in effect; check `podman info` for `rootless: true`.
- **"permission denied" on a path argument** — the path is outside the bind-mounted set. Run from under `$HOME` or one of the beamline roots, or add the path to `BEAMLINE_MOUNTS` at the top of the wrapper. A symlinked home (`/home/beams/$USER` → `/home/beams0/$USER`) is mounted under both spellings, so an absolute path in either form resolves.

## VS Code Dev Container

The repository includes a [Dev Container](https://containers.dev/) configuration at `.devcontainer/devcontainer.json` that builds the developer image, `containers/Dockerfile.dev` — the safe default for contributors without a local GPU — and installs the checkout editable on top. GPU users can instead point the `dockerfile:` field at `../containers/Dockerfile.cuda` (or `../containers/Dockerfile.rocm`) before reopening in the container; those are release images built from `containers/` alone, so set `context:` to `../containers` as well.

1. Install the [Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) extension for VS Code.

2. Open the repository folder in VS Code, then choose **Dev Containers: Reopen in Container** from the Command Palette ({kbd}`Ctrl+Shift+P`).

VS Code will build the image and reopen the workspace inside the container.

## For Maintainers: Publishing Releases

The version is derived from the git tag by `setuptools-scm` — there is no version string to edit anywhere in the tree. Tag first, then build.

The `ptychodus-webapp` web UI is compiled TypeScript that is not tracked in git. Both the `sdist` and `build_py` steps compile it, so the release sdist and wheel each carry `ptychodus/webapp/ui/dist/`, and consumers installing from PyPI never need Node. Setting `PTYCHODUS_WEBAPP_REQUIRE_UI_BUILD=1` turns a missing or stale UI into a build failure instead of a warning — always set it when publishing, so a release can never ship a stale or empty UI.

### Prepare

1. Confirm the release tag is on `HEAD` and no tracked file is modified:

   ```sh
   $ git describe --tags --dirty --match 'v[0-9]*'
   ```

   A `-dirty` suffix or a commit distance means the artifacts will carry a development version, not the release version.

2. Remove stale build artifacts. `setuptools` reuses `build/lib/`, so a leftover tree from an earlier build can ship outdated modules:

   ```sh
   $ rm -rf build dist src/*.egg-info
   ```

3. Put `tsc` on `PATH`. On a host with no Node.js, bootstrap one with `nodeenv`:

   ```sh
   $ uv tool install nodeenv
   $ nodeenv --node=lts --prebuilt ~/.local/node-lts
   $ export PATH="$HOME/.local/node-lts/bin:$PATH"
   $ npm install -g typescript
   ```

   See the "Rebuild the frontend" section of `src/ptychodus/webapp/README.md` for the UI development workflow.

### Build and verify

1. Build the sdist and wheel into `./dist/`. `--no-sources` is required: `[tool.uv.sources]` pins `torch` and `torchvision` to a specific index, which must not leak into the published metadata.

   ```sh
   $ PTYCHODUS_WEBAPP_REQUIRE_UI_BUILD=1 uv build --no-sources
   ```

   The equivalent with `build` is `PTYCHODUS_WEBAPP_REQUIRE_UI_BUILD=1 python -m build`.

2. Confirm the compiled UI is in **both** artifacts. Each count must equal the number of TypeScript sources:

   ```sh
   $ tar -tzf dist/ptychodus-*.tar.gz | grep -c 'ui/dist/.*\.js$'
   $ unzip -Z1 dist/ptychodus-*.whl | grep -c 'ui/dist/.*\.js$'
   $ find src/ptychodus/webapp/ui/src -name '*.ts' | wc -l
   ```

3. Confirm the metadata renders on PyPI:

   ```sh
   $ uvx twine check dist/*
   ```

### Publish

Uploading is irreversible — PyPI does not allow reusing a filename, even after a release is deleted.

```sh
$ uv publish
```

`uv publish` reads a PyPI API token from `UV_PUBLISH_TOKEN`, or accepts `--token`. The equivalent with `twine` is:

```sh
$ python -m twine upload --verbose dist/*
```

### Container images

The release images install ptychodus from PyPI, so build them only after the upload, with the version pinned — unpinned, [scripts/podman/build](../../scripts/podman/build) takes PyPI's latest release, which is the previous one until the upload lands:

```sh
$ PTYCHODUS_VERSION=1.8.0 scripts/podman/build cuda12.6 cuda13.0 cuda13.2
```

Each CUDA base image is about 23 GB, and podman stages every committed layer in `/var/tmp`. Where `/var` is small, point `TMPDIR` at a large filesystem for the build, or the install layer fails with `no space left on device`.

Check each image before handing it out. `torch.__version__` must carry a `+cuXXX` suffix; a bare version means a dependency replaced the base image's CUDA torch with PyPI's generic build:

```sh
$ podman run --rm ptychodus:1.8.0-cuda13.0 ptychodus --version
$ podman run --rm ptychodus:1.8.0-cuda13.0 python3 -c 'import torch; print(torch.__version__)'
```

Convert the variant an HPC site needs to SIF as described under [Apptainer / Singularity](#apptainer--singularity).
