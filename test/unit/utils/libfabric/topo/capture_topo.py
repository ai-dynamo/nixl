#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Amazon.com, Inc. and affiliates.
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
"""Capture this host's hwloc topology as a libfabric topology test fixture.

  capture_topo.py OUT.xml [--raw RAW.xml] [--hostname NAME]...
  capture_topo.py OUT.xml --sanitize IN.xml [--hostname NAME]...

Capture runs `lstopo-no-graphics --whole-io --of xml`, the way the libfabric
plugin loads the topology (every I/O device kept, whole I/O; HWLOC_* variables
are not passed on), and adds as hwloc infos what hwloc does not report but a NIC
choice may depend on:

  on each NVIDIA GPU (PCI object), from NVML and nvidia-smi:
    NIXLC2CLinkSpeeds      GB/s of each active GPU-CPU C2C link, comma separated
    NIXLGPUMemoryNUMANode  NUMA node of the GPU's memory, when it has one of its
                           own (memory, no CPUs)
    NIXLGPUMemorySize      bytes of that NUMA node
    NIXLGPUAddressingMode  nvidia-smi "Addressing Mode" (e.g. ATS, HMM)
  on each RDMA device (OS device), from sysfs:
    NIXLPort1Rate          port 1 rate in Gb/s

hwloc keeps these infos when it loads the XML, so a test reads them with
hwloc_obj_get_info_by_name(). A fact the host cannot report is left out. --raw
also saves the raw capture, which holds instance identifiers (MAC addresses,
GUIDs, serial numbers, host name): keep it out of the repository.

Sanitizing turns the capture, or with --sanitize an existing capture or fixture,
into OUT.xml:

- Info names are allowlisted: what the topology code and its tests read (PCI
  IDs, CPU and GPU models, the infos above, ...) is kept, and any other info is
  dropped and reported, so a newer hwloc that adds an identifier cannot leak it.
  Object attributes (names, cpusets, PCI bus IDs, link speeds) are kept as they
  are, under the checks below.
- Each RDMA device's NodeGUID becomes a synthetic label,
  5a00:0000:<NIC>:<function>, with no bit of the original. Two EFA devices are
  functions of one NIC, and get labels that pair the same way, when their
  NodeGUIDs agree in the low 32 bits but for bit 0 and no other EFA device
  shares that key, as the topology code pairs them. A non-zero SysImageGUID
  becomes 5a01:0000:0000:<n>, equal values alike; all-zero GUIDs stay zero.
- The output keeps the input line for line, apart from the removed or rewritten
  infos, and gains the SPDX header when it has none.

OUT.xml is written only when both input and output parse, they have the same
RDMA devices and the same NIC function pairs, every info left is allowlisted, and
the output holds no removed value (6 or more characters, as written or decoded,
but for a vendor name such as "Amazon EC2" that only vendor infos and asset tags
held), no host name (the input's HostName and its first label, this host's when
capturing, and any given with --hostname), no MAC address, instance ID or IPv4
address, and no GUID but a synthetic label, either as written or once character
references are decoded.
--raw must name another file than OUT.xml.

Fixture names shorten the instance type's "xlarge" to "xl", e.g.
p5en.48xl-topo.xml.
"""

import argparse
import ctypes
import glob
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import date
from xml.sax.saxutils import escape

TIMEOUT = 120  # seconds per external command
log = logging.getLogger("capture_topo")

# --------------------------------------------------------------------------
# Capture
# --------------------------------------------------------------------------

# nvml.h
NVML_SUCCESS = 0
NVML_FI_DEV_C2C_LINK_COUNT = 170
NVML_FI_DEV_C2C_LINK_GET_STATUS = 171
NVML_FI_DEV_C2C_LINK_GET_MAX_BW = 172  # MB/s, per link (scopeId)
MAX_C2C_LINKS = 64
ATTRIBUTE = {'"': "&quot;"}  # escape() table for a double-quoted XML attribute
BUSID = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


class _Value(ctypes.Union):
    _fields_ = [
        ("d", ctypes.c_double),
        ("ui", ctypes.c_uint),
        ("ul", ctypes.c_ulong),
        ("ull", ctypes.c_ulonglong),
        ("sll", ctypes.c_longlong),
        ("si", ctypes.c_int),
    ]


class _FieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_uint),
        ("nvmlReturn", ctypes.c_uint),
        ("value", _Value),
    ]


# nvmlValueType_t -> member of _Value
_VALUE_MEMBER = {1: "ui", 2: "ul", 3: "ull", 4: "sll", 5: "si"}


def run(cmd):
    """stdout of cmd, or an empty string when it is missing, fails or hangs."""
    if shutil.which(cmd[0]) is None:
        return ""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HWLOC_")}
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def read(path):
    """Contents of a text file, or None when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def hwloc_busid(nvidia_busid):
    """00000000:29:00.0 -> 0000:29:00.0, as hwloc names PCI objects."""
    domain, rest = nvidia_busid.lower().split(":", 1)
    return f"{int(domain, 16):04x}:{rest}"


def gpu_memory_node(node):
    """Bytes of a NUMA node that holds memory and no CPUs, else None."""
    base = f"/sys/devices/system/node/node{node}"
    cpus, meminfo = read(f"{base}/cpulist"), read(f"{base}/meminfo")
    if cpus is None or cpus.strip() or meminfo is None:
        return None
    m = re.search(r"MemTotal:\s+(\d+) kB", meminfo)
    return int(m.group(1)) * 1024 if m and int(m.group(1)) else None


def load_nvml():
    """The initialized NVML library, or None."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        return nvml if nvml.nvmlInit_v2() == NVML_SUCCESS else None
    except (OSError, AttributeError):
        return None


def field(nvml, handle, field_id, scope=0):
    """An integer NVML field value, or None."""
    fv = (_FieldValue * 1)()
    fv[0].fieldId, fv[0].scopeId = field_id, scope
    if (
        nvml.nvmlDeviceGetFieldValues(handle, 1, fv) != NVML_SUCCESS
        or fv[0].nvmlReturn != NVML_SUCCESS
        or fv[0].valueType not in _VALUE_MEMBER
    ):
        return None
    return getattr(fv[0].value, _VALUE_MEMBER[fv[0].valueType])


def c2c_link_speeds(nvml, handle):
    """GB/s of each active C2C link of a GPU."""
    speeds = []
    for link in range(
        min(field(nvml, handle, NVML_FI_DEV_C2C_LINK_COUNT) or 0, MAX_C2C_LINKS)
    ):
        if field(nvml, handle, NVML_FI_DEV_C2C_LINK_GET_STATUS, link) == 1:
            bandwidth = field(nvml, handle, NVML_FI_DEV_C2C_LINK_GET_MAX_BW, link)
            if bandwidth:
                speeds.append(f"{bandwidth / 1000:.3f}")
    return speeds


def gpu_facts():
    """NIXL* infos per NVIDIA GPU, keyed by hwloc PCI bus ID."""
    out = run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"])
    busids = {hwloc_busid(b): b for b in out.split() if BUSID.fullmatch(b)}
    facts = {bus: {} for bus in busids}
    if not facts:
        return facts
    nvml = load_nvml()
    try:
        for bus, info in facts.items():
            query = run(["nvidia-smi", "-q", "-i", busids[bus]])
            m = re.search(r"Addressing Mode\s*:\s*(\S+)", query)
            if m and m.group(1) not in ("N/A", "None"):
                info["NIXLGPUAddressingMode"] = m.group(1)
            handle = ctypes.c_void_p()
            if nvml is None or nvml.nvmlDeviceGetHandleByPciBusId_v2(
                busids[bus].encode(), ctypes.byref(handle)
            ):
                continue
            speeds = c2c_link_speeds(nvml, handle)
            if speeds:
                info["NIXLC2CLinkSpeeds"] = ",".join(speeds)
            node = ctypes.c_uint()
            get_node = getattr(nvml, "nvmlDeviceGetNumaNodeId", None)
            if (
                get_node is not None
                and get_node(handle, ctypes.byref(node)) == NVML_SUCCESS
            ):
                size = gpu_memory_node(node.value)
                if size:
                    info["NIXLGPUMemoryNUMANode"] = str(node.value)
                    info["NIXLGPUMemorySize"] = str(size)
    finally:
        if nvml is not None:
            nvml.nvmlShutdown()
    return facts


def rdma_facts():
    """NIXL* infos per RDMA device, keyed by device name."""
    facts = {}
    for port in sorted(glob.glob("/sys/class/infiniband/*/ports/1/rate")):
        m = re.match(r"\s*(\d+(?:\.\d+)?)", read(port) or "")
        if m:
            name = port.split(os.sep)[-4]
            facts[name] = {"NIXLPort1Rate": f"{float(m.group(1)):g}"}
    return facts


def decorate(lines, by_busid, by_name):
    """Add the infos to the PCI objects (by pci_busid) and OS devices (by name).
    Returns the lines and the keys found in the capture."""
    out, found = [], set()
    obj = re.compile(r"^(\s*)<object\s+type=\"(PCIDev|OSDev)\"(.*?)(/?)>\s*$")
    i = 0
    while i < len(lines):
        line = lines[i]
        m = obj.match(line)
        target, infos = None, None
        if m:
            busid = re.search(r'\spci_busid="([^"]+)"', m.group(3))
            name = re.search(r'\sname="([^"]+)"', m.group(3))
            if m.group(2) == "PCIDev" and busid and busid.group(1) in by_busid:
                target = busid.group(1)
                infos = by_busid[target]
            elif m.group(2) == "OSDev" and name and name.group(1) in by_name:
                target = name.group(1)
                infos = by_name[target]
        if target is not None:
            found.add(target)
        if not infos:
            out.append(line)
            i += 1
            continue
        indent = m.group(1) + "  "
        new = [
            f'{indent}<info name="{k}" value="{escape(v, ATTRIBUTE)}"/>\n'
            for k, v in sorted(infos.items())
        ]
        i += 1
        if m.group(4):  # self-closing object: open it to hold the infos
            out.append(line.replace("/>", ">", 1))
            out.extend(new)
            out.append(f"{m.group(1)}</object>\n")
            continue
        out.append(line)
        while i < len(lines) and lines[i].lstrip().startswith("<info"):
            out.append(lines[i])
            i += 1
        out.extend(new)
    return out, found


def capture(raw):
    """This host's topology, decorated (saved to raw too when given), or None."""
    xml = run(["lstopo-no-graphics", "--whole-io", "--of", "xml"])
    if not xml:
        return None
    gpus, rdma_devices = gpu_facts(), rdma_facts()
    lines, found = decorate(xml.splitlines(keepends=True), gpus, rdma_devices)
    if raw:
        write(raw, lines)
    devices = len(re.findall(r'osdev_type="3"', xml))
    guids = len(re.findall(r'name="NodeGUID"', xml))
    version = run(["lstopo-no-graphics", "--version"]).split()
    log.info(
        "hwloc %s, %d RDMA device(s), %d with a NodeGUID, %d NVIDIA GPU(s)",
        version[-1] if version else "?",
        devices,
        guids,
        len(gpus),
    )
    for bus, info in sorted(gpus.items()):
        facts = ", ".join(f"{k}={v}" for k, v in sorted(info.items()))
        log.info("  GPU %s: %s", bus, facts or "-")
    rates = sorted({v["NIXLPort1Rate"] for v in rdma_devices.values()})
    log.info("  RDMA port rates (Gb/s): %s", ", ".join(rates) or "-")
    missing = (set(gpus) | set(rdma_devices)) - found
    if missing:
        warn(f"not found in the capture: {', '.join(sorted(missing))}")
    if devices and not guids:
        warn("no NodeGUID in the capture; each RDMA device counts as a NIC of its own")
    return lines


# --------------------------------------------------------------------------
# Sanitize
# --------------------------------------------------------------------------

KEEP = {
    # PCI devices and bridges
    "PCIVendor",
    "PCIDevice",
    "PCISlot",
    # topology root (identity-free parts)
    "Backend",
    "OSName",
    "Architecture",
    "hwlocVersion",
    "ProcessName",
    # CPUs and CPU kinds
    "CPUVendor",
    "CPUModel",
    "CPUModelNumber",
    "CPUFamilyNumber",
    "CPUStepping",
    "CPUArchitecture",
    "CPUImplementer",
    "CPUPart",
    "CPUVariant",
    "CPURevision",
    "FrequencyMaxMHz",
    "FrequencyBaseMHz",
    "CoreType",
    "LinuxCPUType",
    # block devices (no serial)
    "Size",
    "SectorSize",
    "LinuxDeviceID",
    "Model",
    "Type",
    # GPUs and coprocessors (no UUID or serial)
    "GPUVendor",
    "GPUModel",
    "OpenCLPlatformName",
    "OpenCLPlatformIndex",
    "OpenCLPlatformDeviceIndex",
    "OpenCLGlobalMemorySize",
    "OpenCLDeviceType",
    "OpenCLComputeUnits",
    "CoProcType",
    # RDMA ports (the GID is dropped)
    "Port1State",
    "Port1LID",
    "Port1LMC",
    # added by the capture, see gpu_facts() and rdma_facts()
    "NIXLC2CLinkSpeeds",
    "NIXLGPUMemoryNUMANode",
    "NIXLGPUMemorySize",
    "NIXLGPUAddressingMode",
    "NIXLPort1Rate",
}
GUID_INFOS = ("NodeGUID", "SysImageGUID")  # rewritten, see guid_labels()
INFO = re.compile(r'^(\s*)<info\s+name="([^"]*)"\s+value="([^"]*)"\s*/>\s*$')
GUID = re.compile(r"[0-9a-f]{4}(?::[0-9a-f]{4}){3}", re.IGNORECASE)
LABEL = re.compile(r"\b(?:5a00:0000:[0-9a-f]{4}|5a01:0000:0000):[0-9a-f]{4}\b")
OCTET = r"(25[0-5]|2[0-4]\d|1?\d?\d)"
ZERO = "0000:0000:0000:0000"
EFA_VENDOR = "1d0f"


def guid_int(guid):
    return int(guid.replace(":", ""), 16)


def nic_key(guid):
    """What two functions of one EFA NIC share: NodeGUID low 32 bits but bit 0."""
    return guid_int(guid) & 0xFFFFFFFE


def efa_pairs(guids):
    """The pairs of EFA NodeGUIDs that are two functions of one NIC."""
    groups = {}
    for guid in guids:
        if GUID.fullmatch(guid) and guid != ZERO:
            groups.setdefault(nic_key(guid), []).append(guid)
    return [
        tuple(group)
        for group in groups.values()
        if len(group) == 2
        and (guid_int(group[0]) ^ guid_int(group[1])) & 0xFFFFFFFF == 1
    ]


def rdma(root):
    """RDMA devices in document order: name -> (PCI vendor, NodeGUID or None)."""
    parent = {child: obj for obj in root.iter("object") for child in obj}
    devices = {}
    for obj in root.iter("object"):
        if obj.get("type") != "OSDev":
            continue
        infos = {i.get("name"): i.get("value") for i in obj if i.tag == "info"}
        if obj.get("osdev_type") != "3" and "NodeGUID" not in infos:
            continue
        pci = parent.get(obj)
        vendor = pci.get("pci_type", "")[6:10] if pci is not None else ""
        devices[obj.get("name")] = (vendor, infos.get("NodeGUID"))
    return devices


def nic_pairs(devices):
    """Names of the device pairs that are two functions of one NIC."""
    by_guid = {}
    for name, (vendor, guid) in devices.items():
        if vendor == EFA_VENDOR and guid:
            by_guid.setdefault(guid, []).append(name)
    efa = [g for g, names in by_guid.items() if len(names) == 1]
    return sorted(tuple(sorted(by_guid[g][0] for g in p)) for p in efa_pairs(efa))


def guid_labels(devices, sys_image_guids):
    """Synthetic label per NodeGUID and per SysImageGUID value. A NodeGUID label
    numbers the NIC (one per pair of functions, or per other device, in document
    order) and the function within it, so the labels of a pair differ in bit 0."""
    efa = [g for v, g in devices.values() if v == EFA_VENDOR and g]
    function = {g: (p[0], f) for p in efa_pairs(efa) for f, g in enumerate(p)}
    nic_of, labels = {}, {}
    for _, guid in devices.values():
        if not guid or guid == ZERO or guid in labels:
            continue
        nic, f = function.get(guid, (guid, 0))
        nic_of.setdefault(nic, len(nic_of) + 1)
        labels[guid] = f"5a00:0000:{nic_of[nic]:04x}:{f:04x}"
    images = 0
    for guid in sys_image_guids:
        if guid != ZERO and guid not in labels:
            images += 1
            labels[guid] = f"5a01:0000:0000:{images:04x}"
    return labels


def spdx_header():
    year = date.today().year
    return [
        f"<!-- SPDX-FileCopyrightText: Copyright (c) {year} NVIDIA CORPORATION & "
        "AFFILIATES. All rights reserved. -->\n",
        f"<!-- SPDX-FileCopyrightText: Copyright (c) {year} Amazon.com, Inc. and "
        "affiliates. -->\n",
        "<!-- SPDX-License-Identifier: Apache-2.0 -->\n",
    ]


def decode(value):
    """An attribute value as written, with its character and entity references
    decoded as XML parses them."""
    try:
        return ET.fromstring(f'<i v="{value}"/>').get("v")
    except ET.ParseError:
        return value


def rewrite(lines, labels):
    """Lines with infos allowlisted and GUIDs relabeled, the counts of kept and
    dropped infos, and the values removed: (info name, as written, decoded)."""
    out, kept, dropped, removed = [], {}, {}, []
    for line in lines:
        m = INFO.match(line)
        if not m:
            out.append(line)
            continue
        indent, name, written = m.groups()
        value = decode(written)
        if name in GUID_INFOS and (value == ZERO or value in labels):
            new = labels.get(value, value)
            if not LABEL.fullmatch(value) and value != ZERO:
                removed.append((name, written, value))
                removed += [
                    (name, h, h) for h in (value[:9], value[10:]) if h != "0000:0000"
                ]
            out.append(f'{indent}<info name="{name}" value="{new}"/>\n')
            kept[name] = kept.get(name, 0) + 1
        elif name in KEEP:
            out.append(line)
            kept[name] = kept.get(name, 0) + 1
        else:
            dropped[name] = dropped.get(name, 0) + 1
            removed.append((name, written, value))
    if not any("SPDX-License-Identifier" in line for line in out[:10]):
        at = 1 if out and out[0].startswith("<?xml") else 0
        out[at:at] = spdx_header()
    return out, kept, dropped, removed


def sanitize(lines, hostnames):
    """Sanitized lines, a report, and the checks the output fails (none when it is
    safe to commit)."""
    lines = [line.rstrip("\r\n") + "\n" for line in lines]  # one line ending
    raw = "".join(lines)
    try:
        raw_root = ET.fromstring(raw)
    except ET.ParseError as e:
        return [], [], [f"input does not parse: {e}"]
    devices_raw = rdma(raw_root)
    sys_image = [
        i.get("value") for i in raw_root.iter("info") if i.get("name") == "SysImageGUID"
    ]
    labels = guid_labels(devices_raw, sys_image)
    out, kept, dropped, removed = rewrite(lines, labels)
    text = "".join(out)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        return out, [], [f"output does not parse: {e}"]
    devices = rdma(root)
    pairs_raw, pairs = nic_pairs(devices_raw), nic_pairs(devices)
    fails = []
    if sorted(devices_raw) != sorted(devices):
        fails.append("RDMA device set changed")
    if pairs_raw != pairs:
        fails.append(f"NIC function pairs changed: {pairs_raw} -> {pairs}")
    stray = {i.get("name") for i in root.iter("info")} - KEEP - set(GUID_INFOS)
    if stray:
        fails.append(f"infos not allowlisted: {', '.join(sorted(map(str, stray)))}")
    # the checks run on the text as written and on the values as parsed, so a character
    # reference (&#58;) cannot hide an identifier
    parsed = "\n".join(
        [v for e in root.iter() for v in e.attrib.values()]
        + [t for e in root.iter() for t in (e.text, e.tail) if t and t.strip()]
    )
    scan = "\n".join(LABEL.sub("", t).replace(ZERO, "") for t in (text, parsed))
    # a vendor info names a vendor, not an instance, and kept values may hold that
    # name: a dropped DMIBoardVendor "Amazon EC2" is in the block device model
    # "Amazon EC2 NVMe Instance Storage", a dropped DMIBoardVendor "NVIDIA" may equal
    # GPUVendor. Such a value is exempt unless an info other than a vendor info or
    # an asset tag (EC2 sets the chassis asset tag to "Amazon EC2") held it too.
    vendors = {
        i.get("value")
        for i in raw_root.iter("info")
        if i.get("name", "").endswith("Vendor")
    }
    others = {d for n, _, d in removed if not n.endswith(("Vendor", "AssetTag"))}
    exempt = vendors - others
    leaks = {
        v
        for _, written, decoded in removed
        if decoded not in exempt
        for v in (written, decoded)
        if len(v) >= 6 and v in scan
    }
    if leaks:
        fails.append(f"{len(leaks)} removed value(s) still present")
    named = [
        i.get("value") for i in raw_root.iter("info") if i.get("name") == "HostName"
    ]
    hosts = {h for n in hostnames + named if n for h in (n, n.split(".")[0])}
    if not hosts:
        warn("no host name to check: the input has no HostName; pass --hostname")
    for host in sorted(hosts):
        if re.search(rf"(?<![\w.-]){re.escape(host)}(?![\w-])", scan, re.IGNORECASE):
            fails.append(f"host name {host} present")
    checks = {
        "MAC address": r"\b[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}\b",
        "instance ID": r"\bi-[0-9a-f]{8,17}\b",
        "IPv4 address": rf"\b{OCTET}(\.{OCTET}){{3}}\b",
        "GUID": GUID,
    }
    for what, rx in checks.items():
        if re.search(rx, scan):
            fails.append(f"{what} present")
    report = [
        f"{len(lines)} lines -> {len(out)}",
        "kept infos:    " + ", ".join(f"{k}:{v}" for k, v in sorted(kept.items())),
        "dropped infos: " + ", ".join(f"{k}:{v}" for k, v in sorted(dropped.items())),
        f"RDMA devices {len(devices)}, NICs with two functions {len(pairs)}: "
        + (", ".join("+".join(p) for p in pairs) or "none"),
    ]
    return out, report, fails


# --------------------------------------------------------------------------


def warn(message):
    log.warning("warning: %s", message)


def write(path, lines):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(lines)
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")


def same_file(a, b):
    """Whether two paths name one file: the same path, a symlink or a hard link."""
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("out", metavar="OUT.xml", help="the sanitized fixture to write")
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--raw", metavar="RAW.xml", help="also save the raw capture (has identifiers)"
    )
    source.add_argument(
        "--sanitize",
        metavar="IN.xml",
        help="sanitize an existing capture or fixture instead of capturing this host",
    )
    ap.add_argument(
        "--hostname",
        metavar="NAME",
        action="append",
        default=[],
        help="a host name to remove (repeatable)",
    )
    args = ap.parse_args()
    if args.raw and same_file(args.raw, args.out):
        sys.exit("--raw must name a file other than OUT.xml")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    hostnames = list(args.hostname)
    if args.sanitize is not None:
        text = read(args.sanitize)
        if text is None:
            sys.exit(f"{args.sanitize}: cannot read")
        lines = text.splitlines(keepends=True)
    else:
        lines = capture(args.raw)
        if lines is None:
            sys.exit("lstopo-no-graphics (hwloc) not found or failed")
        host = socket.gethostname()
        hostnames += [host, host.split(".")[0], socket.getfqdn()]
    out, report, fails = sanitize(lines, hostnames)
    log.info("%s -> %s: %s", args.sanitize or "capture", args.out, "\n  ".join(report))
    if fails:
        for fail in fails:
            log.error("FAIL: %s", fail)
        hint = (
            "" if args.sanitize is not None or args.raw else "; --raw saves the capture"
        )
        sys.exit(f"{args.out} not written{hint}")
    write(args.out, out)


if __name__ == "__main__":
    main()
