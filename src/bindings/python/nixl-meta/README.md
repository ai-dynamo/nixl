# nixl

This is a *meta package*. The standard CUDA 13 release installs the CUDA backend
and the CuTe DSL compiler for `nixl.cute`.
Source builds install the backend they were built for unless built
with `-Drelease_wheel=true`.

```bash
pip install nixl
```

The `nixl[cu13]` extra is accepted for backwards compatibility but has no
additional effect.
