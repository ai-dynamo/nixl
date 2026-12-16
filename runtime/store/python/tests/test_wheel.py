# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The installed package carries usable stubs for its public native interface."""

import __future__

import ast
import copy
import importlib.resources
import inspect
import typing

import nixl_store as ns
import pytest


def test_typing_resources_and_public_reexports_are_packaged():
    resources = importlib.resources.files(ns)
    for name in ("py.typed", "_native.pyi", "__init__.pyi"):
        assert resources.joinpath(name).is_file(), name
    tree = ast.parse(resources.joinpath("__init__.pyi").read_text())
    exported = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "_native"
        for alias in node.names
    }
    exported.update(
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    )
    assert exported == set(ns.__all__)


def test_native_stub_annotations_and_call_signatures_are_usable():
    resource = importlib.resources.files(ns).joinpath("_native.pyi")
    source = resource.read_text()
    namespace = {"__name__": "nixl_store._stub_check"}
    exec(
        compile(source, str(resource), "exec", __future__.annotations.compiler_flag),
        namespace,
    )
    constructor = namespace["Connector"].__dict__["__init__"]
    assert typing.get_type_hints(constructor, namespace, namespace) == {
        "socket": str,
        "namespace": bytes,
        "return": type(None),
    }
    classes = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    ]
    assert {node.name for node in classes} == set(ns.__all__) - {"CopyFunction"}
    for node in classes:
        declared, actual = namespace[node.name], getattr(ns, node.name)
        typing.get_type_hints(declared, namespace, namespace)
        for method in (
            value for value in node.body if isinstance(value, ast.FunctionDef)
        ):
            # Compile each overload separately; typing.overload deliberately replaces
            # executable definitions with a dummy function in a .pyi namespace.
            declaration = copy.deepcopy(method)
            declaration.decorator_list = []
            scope = dict(namespace)
            exec(
                compile(
                    ast.Module(body=[declaration], type_ignores=[]),
                    str(resource),
                    "exec",
                    __future__.annotations.compiler_flag,
                ),
                scope,
            )
            expected = scope[method.name]
            decorators = {
                decorator.id
                for decorator in method.decorator_list
                if isinstance(decorator, ast.Name)
            }
            if "property" in decorators:
                assert hasattr(actual, method.name)
            else:
                runtime = (
                    actual
                    if method.name == "__init__"
                    else getattr(actual, method.name)
                )

                is_static = any(
                    isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
                    for decorator in method.decorator_list
                )

                def shape(value, has_receiver):
                    parameters = list(inspect.signature(value).parameters.values())
                    if has_receiver:
                        parameters = parameters[1:]
                    return [
                        (p.name, p.kind, p.default is not inspect.Parameter.empty)
                        for p in parameters
                    ]

                expected_shape = shape(expected, not is_static)
                runtime_shape = shape(
                    runtime, not is_static and method.name != "__init__"
                )
                if "overload" in decorators:
                    # An overload may require an argument that runtime makes optional.
                    assert len(expected_shape) == len(runtime_shape)
                    assert all(
                        left[:2] == right[:2] and (not left[2] or right[2])
                        for left, right in zip(expected_shape, runtime_shape)
                    ), (node.name, method.name)
                else:
                    assert expected_shape == runtime_shape, (node.name, method.name)
            typing.get_type_hints(expected, namespace, namespace)


@pytest.mark.parametrize("name", sorted(set(ns.__all__) - {"CopyFunction"}))
def test_native_stub_subclassability_matches_runtime(name):
    resource = importlib.resources.files(ns).joinpath("_native.pyi")
    namespace = {"__name__": "nixl_store._stub_check"}
    exec(
        compile(
            resource.read_text(),
            str(resource),
            "exec",
            __future__.annotations.compiler_flag,
        ),
        namespace,
    )
    try:
        type(f"Derived{name}", (getattr(ns, name),), {})
    except TypeError:
        subclassable = False
    else:
        subclassable = True
    assert getattr(namespace[name], "__final__", False) is not subclassable, name
