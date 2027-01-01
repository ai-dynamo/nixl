# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the bundled Abseil's flags stay inside libnixl_absl.so.

The symbol check applies only to a NIXL built with the bundled Abseil, and is
skipped otherwise. The import check runs on every build that has a C compiler.
"""

import json
import shutil
import subprocess
import sys

import pytest

# Abseil's own flags: plain names, a string-typed flag's mangled name
# (FLAGS_vmodule[abi:cxx11]), and one of the AbslFlag* default generators.
FLAG_SYMBOLS = (
    "FLAGS_v",
    "FLAGS_minloglevel",
    "_Z13FLAGS_vmoduleB5cxx11",
    "_ZN28AbslFlagDefaultGenForvmodule3GenEPv",
)

# Run in a child process with a report file and FLAG_SYMBOLS as arguments: import
# NIXL, then write the path of the loaded libnixl_absl.so and which of the symbols
# it exports to the report file.
CHECK_NIXL = """
import ctypes
import json
import os
import sys

import nixl._api

path = None
with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
    for line in maps:
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and os.path.basename(fields[5]).startswith("libnixl_absl"):
            path = fields[5].strip()
            break
exported = []
if path:
    library = ctypes.CDLL(path)
    exported = [name for name in sys.argv[2:] if hasattr(library, name)]
with open(sys.argv[1], "w", encoding="utf-8") as report:
    json.dump({"path": path, "exported": exported}, report)
"""


def check_nixl(tmp_path, prelude=""):
    """Run CHECK_NIXL after prelude in a child process and return its report."""
    report = tmp_path / "report.json"
    command = [sys.executable, "-X", "faulthandler", "-c", prelude + CHECK_NIXL]
    result = subprocess.run(
        command + [str(report), *FLAG_SYMBOLS],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(report.read_text(encoding="utf-8"))


def test_bundled_absl_hides_flag_symbols(tmp_path):
    """Look the flag symbols up in the libnixl_absl.so NIXL loads."""
    report = check_nixl(tmp_path)
    if report["path"] is None:
        pytest.skip("NIXL is not built with the bundled Abseil (no libnixl_absl.so)")
    assert not report["exported"], report


def test_import_with_foreign_flags_in_global_scope(tmp_path):
    """Import NIXL with foreign FLAGS_v and FLAGS_minloglevel in the global scope.

    PyTorch's libc10 defines these as plain globals. While libnixl_absl.so
    exports Abseil's FLAGS_v, its references to FLAGS_v bind to such a
    variable, and the flag registration crashes on import.
    """
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler to build the stand-in library")
    source = tmp_path / "foreign_flags.c"
    source.write_text(
        "int FLAGS_v = 0;\nint FLAGS_minloglevel = 0;\n", encoding="utf-8"
    )
    library = tmp_path / "libforeign_flags.so"
    subprocess.run([cc, "-shared", "-fPIC", "-o", library, source], check=True)

    check_nixl(
        tmp_path,
        f"import ctypes\nctypes.CDLL({str(library)!r}, mode=ctypes.RTLD_GLOBAL)\n",
    )
