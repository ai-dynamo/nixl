# nixl

This is a *meta package*. The standard CUDA 13 wheels include the CUDA backend,
the `nixl.cute` bindings and their GPU bitcode.
Source builds install the backend they were built for unless built
with `-Drelease_wheel=true`.

```bash
pip install nixl
```

To also install the CuTe DSL compiler, use `pip install 'nixl[cute]'`.

The `nixl[cu13]` extra is accepted for backwards compatibility but has no
additional effect.
