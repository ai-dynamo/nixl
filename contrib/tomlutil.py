#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from collections.abc import MutableMapping

import tomlkit

parser = argparse.ArgumentParser()
parser.add_argument("--wheel-name", type=str, help="Set the project name")
parser.add_argument("--build-nixl-ep-runtime", choices=("true", "false"))
parser.add_argument("file", type=str, help="The toml file to modify")
args = parser.parse_args()

if not args.wheel_name and args.build_nixl_ep_runtime is None:
    parser.error("nothing to do: pass --wheel-name or --build-nixl-ep-runtime")

try:
    with open(args.file) as f:
        doc = tomlkit.parse(f.read())
except OSError as e:
    parser.error(f"cannot read {args.file}: {e}")

project = doc.get("project")
if not isinstance(project, MutableMapping):
    parser.error(f"{args.file}: no [project] table to update")
if args.wheel_name:
    project["name"] = args.wheel_name

nvml = "nvidia-ml-py>=13.580.65"
dependencies = project.get("dependencies", [])
if not isinstance(dependencies, list):
    parser.error(f"{args.file}: project.dependencies must be an array")
if project.get("name") == "nixl-cu13" and args.build_nixl_ep_runtime == "true":
    if nvml not in dependencies:
        project.setdefault("dependencies", []).append(nvml)
elif nvml in dependencies:
    dependencies.remove(nvml)

with open(args.file, "w") as f:
    f.write(tomlkit.dumps(doc))
