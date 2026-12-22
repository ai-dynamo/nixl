# NIXL Store flow diagrams

The five `.d2` files are the editable sources for the light and dark SVGs used
by the Fern architecture page. Edit the D2 sources and regenerate both themes;
do not edit generated SVGs directly. Solid arrows show requests, and dashed
arrows show results or observed transfer completion.

Install [D2 v0.10.1](https://github.com/d2lang/d2/releases/tag/v0.10.1), then run
from the repository root:

```bash
fern/docs/assets/figures/nixl-store/render.sh
```

The script uses the Dagre layout engine and themes 0 (light) and 200 (dark).
Set `D2_BIN` to use a renderer outside `PATH`. The script checks the D2 version
so local and CI builds use the same renderer.

A CI job can install that version and run:

```bash
fern/docs/assets/figures/nixl-store/render.sh
git diff --exit-code -- fern/docs/assets/figures/nixl-store/
```

This fails when committed SVGs do not match their sources. Commit updated D2
sources and regenerated SVGs together. No browser or Fern server is required
for SVG generation.
