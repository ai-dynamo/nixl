# nixl-rocm

NIXL (NVIDIA Inference Xfer Library) Python bindings for AMD ROCm.

## Install

```bash
pip install nixl-rocm
```

Requirements:

- Linux on x86_64.
- One of these ROCm versions: <!-- rocm-versions -->7.14, 10.1 and 10.2<!-- /rocm-versions -->.
  ROCm is not part of the wheel: use AMD's pip packages, which the PyTorch
  extras below install, or a ROCm install on the host.
- OpenSSL 3 (`libssl.so.3`) on the host. Distributions that ship only OpenSSL
  1.1, such as EL8, are not supported.
- No `nixl` package in the same environment. `nixl` is the CUDA distribution
  and provides the same `nixl` import package.

`nixl-rocm` is the name of the project, not of a module: the wheel provides the
`nixl` import package, and one `nixl_rocm<X>_<Y>` package for each ROCm version
it supports.

`nixl.cute` and `nixl_ep` are CUDA-only. Importing either from this wheel
raises an `ImportError` that says so.

## Install with PyTorch

`nixl-rocm` does not depend on PyTorch. To install AMD's ROCm build of PyTorch
with it, use the command for your ROCm version:

<!-- rocm-pytorch-install: this block and the version list above must match
ROCM_PYTORCH in contrib/wheel_merge_rocm.py, which regenerates them for the
wheel. test/python/test_rocm_wheel_merge.py checks that they do. -->
```bash
# ROCm 10.2 (Python 3.11 or newer)
pip install "nixl-rocm[rocm10.2]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

# ROCm 10.1
pip install "nixl-rocm[rocm10.1]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

# ROCm 7.14
pip install "nixl-rocm[rocm7.14]" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```
<!-- /rocm-pytorch-install -->

- `--extra-index-url` is required. AMD publishes its PyTorch and ROCm packages
  on its own package index, not on PyPI, and each extra pins AMD's PyTorch
  exactly.
- Do not install `torch` from PyPI. It is the CUDA build, and `import nixl`
  fails with it.
- "Python N or newer" means that AMD publishes no PyTorch for that ROCm
  version on an older Python. There pip reports that no matching `torch` is
  available. `nixl-rocm` without the extra still supports that ROCm version.
- The extras need pip 23.3 or newer (`python -m pip install -U pip`). Older
  pip ignores them with a warning and installs no PyTorch.
- AMD's PyTorch depends on AMD's pip ROCm packages (`rocm`, `rocm-sdk-core`,
  `rocm-sdk-libraries`). The extra installs them too, and `nixl-rocm` uses
  that ROCm.
- Recent releases of AMD's PyTorch keep their GPU kernels in a device
  package for each GPU architecture, which the extra cannot choose for you. Add
  `"torch[device-<arch>]"` to the command, for example
  `"torch[device-gfx1201]"`; `rocminfo` prints the architecture as
  `Name: gfx...`. Without it `torch.cuda.is_available()` is true and the
  first operation on the GPU fails with `hipErrorInvalidKernelFile`
  ("invalid kernel file"). `nixl-rocm` itself does not need the device
  package.

To use AMD's pip ROCm without PyTorch, replace `"nixl-rocm[rocm<X.Y>]"` in the
command for your ROCm version with `nixl-rocm "rocm==<X.Y.Z>"`.

## How ROCm is found

The wheel holds one build of NIXL, called a backend, for each supported ROCm
version. `import nixl` uses the backend for the first ROCm it finds, in this
order:

1. The ROCm already loaded in the process, for example by an earlier
   `import torch` of AMD's PyTorch, which loads its pip ROCm.
2. The ROCm version an imported PyTorch was built for (the `+rocm<X.Y.Z>` in
   its version), for a PyTorch that bundles its own ROCm.
3. `$ROCM_PATH`.
4. AMD's pip ROCm packages.
5. `/opt/rocm`, if `ROCM_PATH` is not set.

For `$ROCM_PATH` and `/opt/rocm`, ROCm can be in the directory itself, in its
`core` subdirectory, or in its `core-<X.Y>` subdirectory when there is exactly
one.

`import nixl` also loads the HIP runtime of the ROCm it found, so
`LD_LIBRARY_PATH` does not have to name it.

`import nixl` does not import PyTorch to find ROCm. A ROCm PyTorch that is
installed but not imported is imported only when none of the places above has a
ROCm: such a PyTorch bundles its own ROCm, and importing it loads that ROCm,
which `import nixl` then uses.

With several ROCm versions installed, set `ROCM_PATH` to the one to use:

```bash
export ROCM_PATH=/opt/rocm/core-<X.Y>
```

`ROCM_PATH` only takes effect when no ROCm is loaded yet and PyTorch has not
been imported. If your program imports AMD's PyTorch before `nixl`, `import
nixl` uses the ROCm that PyTorch loaded: to change the ROCm version, install the
PyTorch for that version. A PyTorch that is installed and not imported does not
override `ROCM_PATH`.

## Troubleshooting

- **A warning that it could not tell which ROCm install to use.** No ROCm was
  found, or several `core-<X.Y>` versions are installed side by side.
  `import nixl` then uses the backend for the newest ROCm version, which may
  not be the ROCm you have. Set `ROCM_PATH` to your ROCm.
- **An error that there is no backend for the detected ROCm version.** That
  ROCm version is not supported. The message says where the version was read
  from:
  - An imported PyTorch, or a loaded HIP runtime: the process already uses that
    ROCm, and `ROCM_PATH` does not change it. Install the PyTorch for a
    supported ROCm version.
  - A directory: if it is not the ROCm you meant to use, set `ROCM_PATH`.
- **An error that a CUDA build of PyTorch was found.** `torch` was installed
  from PyPI. Run `pip uninstall torch`, then the command for your ROCm version
  under "Install with PyTorch".
- **`nixl` and `nixl-rocm` are both installed.** Run
  `pip uninstall nixl nixl-cu12 nixl-cu13`, then
  `pip install --force-reinstall --no-deps nixl-rocm`. If `torch` is the CUDA
  build from PyPI, replace it as well, as in the previous item.
