# nixl

This is a *meta package*. The standard CUDA 13 wheels include the CUDA backend,
the `nixl.cute` bindings and their GPU bitcode.
Source builds install the backend they were built for unless built
with `-Drelease_wheel=true`.

```bash
pip install nixl
```

With the standard CUDA 13 wheels, `pip install 'nixl[cute]'` also installs the
CuTe DSL compiler. For source builds, pass `-Dbuild_cute=true` to include
`nixl.cute` and the `[cute]` extra.

The `nixl[cu13]` extra is accepted for backwards compatibility but has no
additional effect.
