# error

Crate-wide error type. Every fallible public API in `ssd_pooling` returns
`ssd_pooling::Result<T>` (`std::result::Result<T, ssd_pooling::Error>`). The module is
a leaf: it depends on nothing else in the crate.

## Variants and Python mapping

`Error` is a `thiserror` enum. Each variant maps to a Python exception class,
exposed through `Error::kind()` as an `ErrorKind`:

| Variant                  | `ErrorKind`        | Python exception |
|--------------------------|--------------------|------------------|
| `InvalidArgument(String)`| `ErrorKind::Value` | `ValueError`     |
| `Runtime(String)`        | `ErrorKind::Runtime` | `RuntimeError` |
| `Rt(Box<dyn Error>)`     | `ErrorKind::Runtime` | `RuntimeError` |
| `Io(std::io::Error)`     | `ErrorKind::Runtime` | `RuntimeError` |

`Display` prints the inner message verbatim (`Io` is prefixed with `io: `).

## Constructing errors

```rust
use ssd_pooling::{Error, Result};

fn check(n: usize) -> Result<usize> {
    if n == 0 {
        return Err(Error::invalid("n must be positive")); // ValueError
    }
    if n > 1024 {
        return Err(Error::runtime(format!("too many: {n}"))); // RuntimeError
    }
    Ok(n)
}
```

`std::io::Error` converts automatically with `?` (`#[from]`). Errors from the
NIXL runtime bridge are wrapped in `Error::Rt`; the `From` conversion is
provided by the `nixl_rt` module, so `?` works on its results as well.

## Translating to Python

```rust
use ssd_pooling::{Error, ErrorKind};
use pyo3::exceptions::{PyRuntimeError, PyValueError};

fn to_py_err(e: Error) -> pyo3::PyErr {
    let msg = e.to_string();
    match e.kind() {
        ErrorKind::Value => PyValueError::new_err(msg),
        ErrorKind::Runtime => PyRuntimeError::new_err(msg),
    }
}
```

## Matching in tests and callers

```rust
let err = check(0).unwrap_err();
assert_eq!(err.kind(), ssd_pooling::error::ErrorKind::Value);
```

Prefer matching on `kind()` rather than on message text.

## Rules

- `Error` is `Send + Sync + 'static`-compatible (the boxed source is
  `Send + Sync`), so it can cross threads and be stored in async results.
- `Error` is not `Clone` and not `PartialEq`; compare `kind()` or
  `to_string()`.
- Modules with their own detailed error enums (e.g. transfer or codec errors)
  keep those local and convert into `Error::Runtime`/`Error::InvalidArgument`
  at the module boundary.
