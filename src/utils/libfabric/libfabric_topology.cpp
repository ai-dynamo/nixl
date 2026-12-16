/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 Amazon.com, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "libfabric_topology.h"
#include "libfabric_common.h"
#include "common/nixl_log.h"

#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <set>
#include <map>
#include <climits>
#include <cmath>
#include <tuple>

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>

#ifdef HAVE_CUDA
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#endif

nixlLibfabricTopology::nixlLibfabricTopology(const nixl_b_params_t &custom_params)
    : num_aws_accel(0),
      num_nvidia_accel(0),
      num_amd_accel(0),
      num_numa_nodes(0),
      num_devices(0),
      topology_discovered(false),
      hwloc_topology(nullptr),
      avg_numa_speed(0),
      avg_nic_speed(0),
      avg_nic_upstream_speed(0),
      has_pcie_devices_(false),
      nics_set_(false) {

    // NOTE: corresponding env var is NIXL_LIBFABRIC_NICS, and it overrides the custom parameter
    nics_set_ = LibfabricUtils::getCustomStringParam(custom_params, "nics", nics_) == NIXL_SUCCESS;
    std::transform(
        nics_.begin(), nics_.end(), nics_.begin(), [](unsigned char c) { return std::tolower(c); });

    NIXL_TRACE << "Starting automatic topology discovery";

    // Discover topology immediately - hard error if it fails
    nixl_status_t status = discoverTopology();
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "Topology discovery failed - no suitable network providers found";
        throw std::runtime_error(
            "Failed to discover system topology - cannot proceed without topology information");
    }
    NIXL_TRACE << "Topology discovery completed successfully";
    printTopologyInfo();
}

nixlLibfabricTopology::~nixlLibfabricTopology() {
    cleanupHwlocTopology();
}

nixl_status_t
nixlLibfabricTopology::discoverTopology() {
    NIXL_TRACE << "Starting hwloc-based topology discovery";
    // Initialize hwloc topology
    nixl_status_t status = initHwlocTopology();
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to initialize hwloc topology";
        return status;
    }

    // Discover accelerators from hwloc early, before provider selection. This lets
    // the Neuron/EFA preflight (below) fire even when the libfabric provider falls
    // back to tcp/sockets (see PR discussion on ai-dynamo/nixl#1994). The EFA path
    // relies on num_aws_accel / num_nvidia_accel being populated for the preflight
    // check; discoverHwlocTopology() skips its own discoverAccelWithHwloc() call
    // because it was already made here.
    status = discoverAccelWithHwloc();
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to discover accelerators from hwloc";
        return status;
    }

    status = discoverProviderWithDevices();
    if (status != NIXL_SUCCESS) {
        return status;
    }
    // build the topology mapping regardless of provider
    status = buildPcieToLibfabricMapping();
    if (status != NIXL_SUCCESS) {
        if (provider_name == "efa") {
            NIXL_ERROR << "Failed to build PCIe to Libfabric mapping - this is required for EFA "
                          "topology discovery";
        } else {
            NIXL_ERROR << "Failed to build PCIe to libfabric mapping (provider: " << provider_name
                       << ")";
        }
        return status;
    }
    // For EFA / CXI devices, build PCIe to Libfabric device mapping and full topology
    if (provider_name == "efa" || provider_name == "cxi") {
        // Discover hardware topology using hwloc
        status = discoverHwlocTopology();
        if (status != NIXL_SUCCESS) {
            NIXL_ERROR << "Failed to discover hwloc topology";
            return status;
        }

        // build nic info map regardless of accelerator to EFA / CXI mapping
        buildNicInfoMap();

        neuronEfaPreflightForEfaProvider();

        // Build nVidia accelerator to EFA / CXI mapping based on PCIe topology
        if (num_nvidia_accel > 0 || num_amd_accel > 0) {
            status = buildAccelToEfaMapping();
            if (status != NIXL_SUCCESS) {
                NIXL_ERROR << "Failed to build accelerator to EFA / CXI mapping";
                return status;
            }
            orderUnusedDevicesLast();
        }
    } else {
        // For TCP/sockets devices, bypass complex topology discovery
        NIXL_INFO << "Using simplified topology for " << provider_name
                  << " devices (no topology mapping needed)";

        neuronEfaPreflightForNonEfaProvider();

        // Set basic values without hwloc discovery
        num_nvidia_accel = 0; // TCP doesn't need accelerator topology
        num_aws_accel = 0; // TCP doesn't need accelerator topology
        num_numa_nodes = 1; // Simple fallback

        // For TCP/sockets devices, no accelerator-mapping required.
        NIXL_INFO << "TCP devices available globally - no accelerator-specific mapping required";
    }
    topology_discovered = true;
    NIXL_TRACE << "Topology discovery completed successfully";
    return NIXL_SUCCESS;
}

// Preflight: warn on Neuron-accelerator vs EFA-NIC count mismatches when the
// libfabric EFA provider is selected. AWS Trainium instances that support DI
// need one EFA NIC per Neuron device (e.g. 16 per-device EFA NICs on
// trn2.48xlarge). Some smaller Neuron instance types (e.g. trn2.3xlarge) expose
// only a single host-level EFA NIC and are not sufficient for FI_HMEM_NEURON
// memory registration on all Neuron devices. Also, EFA-typed NICs must be
// attached explicitly at instance launch time via
// `--network-interfaces InterfaceType=efa`; the AWS default only attaches an
// ENA NIC. Warn here so users see a clear diagnostic at plugin init rather than
// a mysterious fi_mr_reg -EINVAL later during memory registration.
//
// Called from the EFA / CXI branch of discoverTopology(); returns without any
// log message on CXI hosts, since Neuron devices don't coexist with CXI
// (HPE Slingshot) interconnects.
void
nixlLibfabricTopology::neuronEfaPreflightForEfaProvider() {
    if (provider_name != "efa") {
        return;
    }
    if (!(num_aws_accel > 0 && num_nvidia_accel == 0)) {
        return;
    }
    const size_t efa_nic_count = nic_info_map.size();
    if (efa_nic_count == 0) {
        NIXL_WARN << "Discovered " << num_aws_accel
                  << " Neuron accelerator(s) but 0 EFA NIC(s) with usable PCIe topology; "
                     "FI_HMEM_NEURON memory registration will fail. On AWS, launch the instance "
                     "with EFA network interfaces attached (e.g. `--network-interfaces "
                     "InterfaceType=efa` per NetworkCardIndex). On trn2.48xlarge attach 16 "
                     "EFA NICs (one per Neuron device); on Trn3 attach the count matching the "
                     "instance size. Instance types without any per-Neuron-device EFA "
                     "(e.g. trn2.3xlarge, which exposes only a single host-level EFA) are not "
                     "supported by the libfabric plugin for VRAM_SEG memory transfers.";
    } else if (static_cast<int>(efa_nic_count) < num_aws_accel) {
        NIXL_WARN << "Discovered " << num_aws_accel << " Neuron accelerator(s) but only "
                  << efa_nic_count
                  << " EFA NIC(s) with usable PCIe topology. Three cases: "
                     "(1) trn1.32xlarge has 16 Neuron devices and 8 EFA NICs by design "
                     "(2 Neurons share each EFA); if this is trn1.32xlarge, the plugin "
                     "works and this warning can be ignored. "
                     "(2) trn2.3xlarge (or a similar smaller Trn2 with only a single "
                     "host-level EFA and no per-device EFA) cannot register Neuron device "
                     "memory for RDMA; use trn2.48xlarge instead. "
                     "(3) trn2.48xlarge or a larger Trn2/Trn3 instance launched without "
                     "all EFA NICs attached: verify that all EFA network interfaces were "
                     "attached at launch time via `--network-interfaces InterfaceType=efa` "
                     "for each NetworkCardIndex (the AWS default attaches only an ENA NIC, "
                     "not EFA). FI_HMEM_NEURON memory registration will fail for Neuron "
                     "devices without a paired EFA NIC.";
    } else if (static_cast<int>(efa_nic_count) > num_aws_accel &&
               (static_cast<int>(efa_nic_count) % num_aws_accel) != 0) {
        NIXL_WARN << "Discovered " << num_aws_accel << " Neuron accelerator(s) and "
                  << efa_nic_count
                  << " EFA NIC(s); NIC count is not a multiple of Neuron count, "
                     "rail selection policy may be sub-optimal";
    } else {
        NIXL_INFO << "Neuron/EFA preflight: " << num_aws_accel << " Neuron device(s), "
                  << efa_nic_count << " EFA NIC(s) (" << (efa_nic_count / num_aws_accel)
                  << " NIC(s) per Neuron device)";
    }
}

// Preflight for the TCP/sockets fallback with Neuron accelerators present: this
// typically means the instance has Neuron devices but no EFA NIC was found
// (either the instance type has no per-Neuron-device EFA, or it was launched
// without any EFA-typed network interfaces). Called before num_aws_accel is
// cleared in the TCP branch of discoverTopology().
void
nixlLibfabricTopology::neuronEfaPreflightForNonEfaProvider() {
    if (!(num_aws_accel > 0 && num_nvidia_accel == 0)) {
        return;
    }
    NIXL_WARN << "Discovered " << num_aws_accel
              << " Neuron accelerator(s) but the libfabric provider selected `" << provider_name
              << "` (no EFA). FI_HMEM_NEURON memory registration is not available on the `"
              << provider_name
              << "` provider. On AWS, launch the instance with EFA network interfaces attached "
                 "(e.g. `--network-interfaces InterfaceType=efa` per NetworkCardIndex). On "
                 "trn2.48xlarge attach 16 EFA NICs (one per Neuron device); on Trn3 attach the "
                 "count matching the instance size. Instance types without any per-Neuron-device "
                 "EFA (e.g. trn2.3xlarge, which exposes only a single host-level EFA) are not "
                 "supported by the libfabric plugin for VRAM_SEG memory transfers.";
}

nixl_status_t
nixlLibfabricTopology::discoverProviderWithDevices() {
    // Use the utility function from libfabric_common
    auto network_device = LibfabricUtils::getAvailableNetworkDevices();
    provider_name = network_device.first;
    all_devices = network_device.second;

    num_devices = all_devices.size();

    // Set device type based on discovered provider
    if (provider_name == "efa") {
        NIXL_INFO << "Discovered " << num_devices << " EFA devices";
    } else if (provider_name == "cxi") {
        NIXL_INFO << "Discovered " << num_devices << " CXI devices";
    } else if (provider_name == "tcp" || provider_name == "sockets") {
        NIXL_INFO << "Discovered " << num_devices << " " << provider_name
                  << " devices (TCP fallback)";
    } else if (provider_name == "none" || all_devices.empty()) {
        NIXL_ERROR << "No network devices found";
        return NIXL_ERR_BACKEND;
    }

    for (size_t i = 0; i < all_devices.size(); ++i) {
        NIXL_TRACE << "Network device " << i << ": " << all_devices[i]
                   << " (provider=" << provider_name << ")";
    }
    return NIXL_SUCCESS;
}

std::vector<std::string>
nixlLibfabricTopology::getEfaDevicesForPci(const std::string &pci_bus_id) const {
    // Normalize PCI bus ID format to match hwloc format
    // CUDA format: "0000:59:00.0" → hwloc format: "0:59:00.0"
    unsigned int domain, bus, device, function;
    if (sscanf(pci_bus_id.c_str(), "%x:%x:%x.%x", &domain, &bus, &device, &function) == 4) {
        char normalized_pci[32];
        snprintf(normalized_pci,
                 sizeof(normalized_pci),
                 "%x:%02x:%02x.%x",
                 domain,
                 bus,
                 device,
                 function);
        std::string normalized_id(normalized_pci);

        // GPU query, lookup based on GPU BDF
        if (auto it = pci_to_efa_devices.find(normalized_id); it != pci_to_efa_devices.end()) {
            NIXL_DEBUG << "Found EFA devices for PCI " << pci_bus_id << " (normalized to "
                       << normalized_id << ")";
            return it->second;
        }

        // Neuron query, lookup based on EFA BDF
        if (auto it = pcie_to_libfabric_map.find(normalized_id);
            it != pcie_to_libfabric_map.end()) {
            NIXL_DEBUG << "Found EFA devices for PCI " << pci_bus_id << " (normalized to "
                       << normalized_id << ")";
            return {it->second};
        }

        // PCI ID parsed successfully but not found in mapping
        NIXL_WARN << "PCI bus ID " << pci_bus_id << " (normalized to " << normalized_id
                  << ") not found in accelerator-EFA mapping, returning all devices";
    } else {
        // Failed to parse PCI bus ID format
        NIXL_WARN << "Failed to parse PCI bus ID format: " << pci_bus_id
                  << ", returning all devices";
    }

    return all_devices;
}

bool
nixlLibfabricTopology::isValidDevice(const std::string &efa_device) const {
    return std::find(all_devices.begin(), all_devices.end(), efa_device) != all_devices.end();
}

uint16_t
nixlLibfabricTopology::getDeviceNumaNode(const std::string &efa_device) const {
    int device_numa_node = -1;
    NicInfoMap::const_iterator itr = nic_info_map.find(efa_device);
    if (itr == nic_info_map.end()) {
        NIXL_WARN << "EFA device " << efa_device << " not found in nic_info_map";
    } else {
        device_numa_node = itr->second.numa_node_id;
        if (device_numa_node == INVALID_NUMA_NODE_ID) {
            NIXL_INFO << "EFA device " << efa_device << " is not associated with a NUMA node";
        } else {
            NIXL_DEBUG << "EFA device " << efa_device << " is on NUMA node " << device_numa_node;
        }
    }
    return device_numa_node;
}

bool
nixlLibfabricTopology::getPcieDevData(const std::string &efa_device,
                                      uint16_t &numa_node_id,
                                      size_t &device_link_speed,
                                      uint16_t &parent_switch_domain,
                                      uint8_t &parent_switch_bus_id,
                                      size_t &parent_switch_link_speed) const {
    bool found = false;
    NicInfoMap::const_iterator itr = nic_info_map.find(efa_device);
    if (itr == nic_info_map.end()) {
        NIXL_WARN << "EFA device " << efa_device << " not found in nic_info_map";
    } else {
        found = true;
        numa_node_id = itr->second.numa_node_id;
        device_link_speed = itr->second.upstream_link_speed;
        parent_switch_domain = itr->second.parent_switch_domain;
        parent_switch_bus_id = itr->second.parent_switch_bus_id;
        parent_switch_link_speed = itr->second.parent_switch_link_speed;
        NIXL_DEBUG << "EFA device " << efa_device << " has upstream link speed "
                   << device_link_speed << " Gbps, and is associated with NUMA node "
                   << numa_node_id << " through PCIe switch on domain/bus-id "
                   << parent_switch_domain << "/" << parent_switch_bus_id
                   << " with upstream link speed of " << parent_switch_link_speed << " Gbps";
    }
    return found;
}

size_t
nixlLibfabricTopology::getNumaRailCount() const {
    size_t numa_rail_count = 0;
    size_t numa_node_count = numa_speed_map.size();
    if (numa_node_count > 0) {
        numa_rail_count = nic_info_map.size() / numa_node_count;
    }
    return numa_rail_count;
}

void
nixlLibfabricTopology::printTopologyInfo() const {
    NIXL_INFO << "Topology: " << num_numa_nodes << " NUMA nodes, " << num_devices << " NICs, "
              << num_nvidia_accel << " NVIDIA GPUs, " << num_amd_accel << " AMD GPUs, "
              << num_aws_accel << " AWS accelerators";
    if (avg_nic_speed > 0) {
        NIXL_INFO << "Avg NIC bandwidth: " << avg_nic_speed << " Gbps";
    }
    NIXL_TRACE << "=== Libfabric Topology Information ===";
    NIXL_TRACE << "Topology discovered: " << (topology_discovered ? "Yes" : "No");
    NIXL_TRACE << "Number of AWS Neuron accelerators: " << num_aws_accel;
    NIXL_TRACE << "Number of NUMA nodes: " << num_numa_nodes;
    NIXL_TRACE << "Number of EFA devices: " << num_devices;
    NIXL_TRACE << "EFA devices: ";
    for (size_t i = 0; i < all_devices.size(); ++i) {
        NIXL_TRACE << "  [" << i << "] " << all_devices[i];
    }
    NIXL_TRACE << "Accelerator-PCI → EFA mapping:";
    for (const auto &pair : pci_to_efa_devices) {
        std::stringstream ss;
        ss << "Accelerator-PCI " << pair.first << " → [";
        for (size_t i = 0; i < pair.second.size(); ++i) {
            if (i > 0) {
                ss << ", ";
            }
            ss << pair.second[i];
        }
        ss << "]";
        NIXL_INFO << ss.str();
    }
    NIXL_TRACE << "Host memory (DRAM) will limit number of EFA devices used per-NUMA node "
                  "according to maximum PCIe switch bandwidth";
    NIXL_TRACE << "=====================================";
}

std::string
nixlLibfabricTopology::getTopologyString() const {
    std::stringstream ss;
    ss << "Libfabric Topology: ";
    ss << "AWS_Accelerators=" << num_aws_accel << ", ";
    ss << "NUMA=" << num_numa_nodes << ", ";
    ss << "EFA=" << num_devices << ", ";
    ss << "Discovered=" << (topology_discovered ? "Yes" : "No");
    return ss.str();
}

// hwloc-based implementation methods

nixl_status_t
nixlLibfabricTopology::initHwlocTopology() {
    if (hwloc_topology) {
        cleanupHwlocTopology();
    }

    // Initialize hwloc_topology to nullptr first for safety
    hwloc_topology = nullptr;

    int ret = hwloc_topology_init(&hwloc_topology);
    if (ret != 0) {
        NIXL_ERROR << "Failed to initialize hwloc topology: " << ret;
        hwloc_topology = nullptr;
        return NIXL_ERR_BACKEND;
    }

    // Verify topology was properly initialized
    if (!hwloc_topology) {
        NIXL_ERROR << "hwloc_topology_init succeeded but topology is null";
        return NIXL_ERR_BACKEND;
    }

    // Enable I/O device discovery - this is the key to seeing EFA devices!
#if (HWLOC_API_VERSION >= 0x00020000)
    enum hwloc_type_filter_e filter = HWLOC_TYPE_FILTER_KEEP_ALL;
    ret = hwloc_topology_set_io_types_filter(hwloc_topology, filter);
    if (ret != 0) {
        NIXL_WARN << "Failed to set IO types filter: " << ret << ", continuing anyway";
    }
#else
    unsigned long flags = hwloc_topology_get_flags(hwloc_topology);
    flags |= HWLOC_TOPOLOGY_FLAG_WHOLE_IO;
    ret = hwloc_topology_set_flags(hwloc_topology, flags);
    if (ret != 0) {
        NIXL_WARN << "Failed to set WHOLE_IO flag: " << ret << ", continuing anyway";
    }
#endif

    // Add additional safety check before loading
    if (!hwloc_topology) {
        NIXL_ERROR << "hwloc topology became null before loading";
        return NIXL_ERR_BACKEND;
    }

    ret = hwloc_topology_load(hwloc_topology);
    if (ret != 0) {
        NIXL_ERROR << "Failed to load hwloc topology: " << ret;
        // Clean up the partially initialized topology to prevent double-free
        if (hwloc_topology) {
            hwloc_topology_destroy(hwloc_topology);
            hwloc_topology = nullptr;
        }
        return NIXL_ERR_BACKEND;
    }

    // Final verification that topology loaded successfully
    if (!hwloc_topology) {
        NIXL_ERROR << "hwloc topology became null after loading";
        return NIXL_ERR_BACKEND;
    }

    NIXL_TRACE << "hwloc topology initialized successfully with IO device support";
    return NIXL_SUCCESS;
}

void
nixlLibfabricTopology::cleanupHwlocTopology() {
    if (hwloc_topology) {
        hwloc_topology_destroy(hwloc_topology);
        hwloc_topology = nullptr;
    }
}

nixl_status_t
nixlLibfabricTopology::discoverHwlocTopology() {
    if (!hwloc_topology) {
        NIXL_ERROR << "hwloc topology not initialized";
        return NIXL_ERR_BACKEND;
    }
    // Note: discoverAccelWithHwloc() is intentionally NOT called here. It is
    // called earlier from discoverTopology(), before provider selection, so
    // that num_aws_accel / num_nvidia_accel are available for the Neuron/EFA
    // preflight in both the EFA and TCP-fallback paths.
    nixl_status_t status = discoverRDMADevicesWithHwloc();
    if (status != NIXL_SUCCESS) {
        NIXL_ERROR << "Failed to discover EFA devices with hwloc";
        return status;
    }
    // Discover NUMA topology
    num_numa_nodes = hwloc_get_nbobjs_by_type(hwloc_topology, HWLOC_OBJ_NUMANODE);
    if (num_numa_nodes == 0) {
        num_numa_nodes = 1; // Fallback to single NUMA node
    }
    NIXL_TRACE << "Discovered " << num_aws_accel << " AWS accelerators and " << num_numa_nodes
               << " NUMA nodes via hwloc";
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricTopology::discoverAccelWithHwloc() {
    num_aws_accel = 0;
    num_nvidia_accel = 0;
    num_amd_accel = 0;
    // Find all PCI devices and log detailed information
    hwloc_obj_t pci_obj = nullptr;
    while ((pci_obj = hwloc_get_next_pcidev(hwloc_topology, pci_obj)) != nullptr) {
        const bool is_nvidia_accel = isNvidiaAccel(pci_obj);
        const bool is_neuron_accel = isNeuronAccel(pci_obj);
        const bool is_amd_accel = isAmdAccel(pci_obj);

        if (is_nvidia_accel || is_neuron_accel || is_amd_accel) {
            std::string pcie_addr = getPcieAddressFromHwlocObj(pci_obj);
            // Get device and vendor info
            uint16_t vendor_id = pci_obj->attr->pcidev.vendor_id;
            uint16_t device_id = pci_obj->attr->pcidev.device_id;
            uint16_t class_id = pci_obj->attr->pcidev.class_id;

            const char *vendor_name = is_nvidia_accel ? "NVIDIA" : is_amd_accel ? "AMD" : "NEURON";

            NIXL_TRACE << "Found " << vendor_name << " accelerator: " << pcie_addr
                       << " (vendor=" << std::hex << vendor_id << ", device=" << device_id
                       << ", class=" << class_id << std::dec << ")";

            if (is_nvidia_accel) {
                num_nvidia_accel++;
            } else if (is_amd_accel) {
                num_amd_accel++;
            } else {
                num_aws_accel++;
            }
        }
    }

    NIXL_TRACE << "Discovered " << num_nvidia_accel << " NVIDIA, " << num_amd_accel << " AMD, and "
               << num_aws_accel << " Neuron accelerators via hwloc";

    // If we found more than 8 NVIDIA accelerators on P5en, investigate further
    if (num_nvidia_accel > 8) {
        NIXL_WARN << "Found " << num_nvidia_accel
                  << " NVIDIA accelerators, but P5en should have 8. Investigating...";

        // List all NVIDIA devices to understand what we're seeing
        pci_obj = nullptr;
        int accel_count = 0;
        while ((pci_obj = hwloc_get_next_pcidev(hwloc_topology, pci_obj)) != nullptr) {
            if (pci_obj->attr->pcidev.vendor_id == 0x10de) { // NVIDIA
                std::string pcie_addr = getPcieAddressFromHwlocObj(pci_obj);
                uint16_t device_id = pci_obj->attr->pcidev.device_id;
                uint16_t class_id = pci_obj->attr->pcidev.class_id;

                NIXL_WARN << "NVIDIA device " << accel_count << ": " << pcie_addr << " (device"
                          << std::hex << device_id << ", class=" << class_id << std::dec << ")";
                accel_count++;
            }
        }
    }
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricTopology::discoverRDMADevicesWithHwloc() {
    // Provider devices are already discovered via libfabric
    // This method validates the hwloc discovery matches libfabric discovery
    int hwloc_provider_count = 0;
    hwloc_obj_t pci_obj = nullptr;
    while ((pci_obj = hwloc_get_next_pcidev(hwloc_topology, pci_obj)) != nullptr) {
        const std::string pcie_addr = getPcieAddressFromHwlocObj(pci_obj);
        if (!pcie_addr.empty() &&
            pcie_to_libfabric_map.find(pcie_addr) != pcie_to_libfabric_map.end()) {
            hwloc_provider_count++;
            NIXL_TRACE << "Found " << getProviderName() << " device via hwloc: " << pcie_addr;
        }
    }

    NIXL_TRACE << "hwloc found " << hwloc_provider_count << " " << getProviderName()
               << " devices, libfabric found " << num_devices;

    if (hwloc_provider_count != num_devices) {
        NIXL_DEBUG << "Mismatch between hwloc (" << hwloc_provider_count << ") and libfabric ("
                   << num_devices << ") " << getProviderName() << " device counts";
    }

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricTopology::buildPcieToLibfabricMapping() {
    pcie_to_libfabric_map.clear();
    libfabric_to_pcie_map.clear();

    // Get EFA device info with PCIe addresses from libfabric
    struct fi_info *hints, *info;

    hints = fi_allocinfo();
    if (!hints) {
        NIXL_ERROR << "Failed to allocate fi_info for PCIe mapping";
        return NIXL_ERR_BACKEND;
    }

    // Configure hints for the discovered provider
    // This ensures consistency between device discovery and PCIe mapping
    if (provider_name == "cxi") {
        hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_HMEM | FI_MR_VIRT_ADDR | FI_MR_ALLOCATED |
            FI_MR_PROV_KEY | FI_MR_ENDPOINT;
    }
    hints->fabric_attr->prov_name = strdup(provider_name.c_str());

    int ret = fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &info);
    if (ret) {
        NIXL_ERROR << "fi_getinfo failed for PCIe mapping with provider " << provider_name << ": "
                   << fi_strerror(-ret);
        fi_freeinfo(hints);
        return NIXL_ERR_BACKEND;
    }

    for (struct fi_info *cur = info; cur; cur = cur->next) {
        if (cur->domain_attr && cur->domain_attr->name && cur->nic && cur->nic->bus_attr) {
            has_pcie_devices_ = true;
            std::string libfabric_name = cur->domain_attr->name;
            // Extract PCIe address from bus_attr if available
            if (cur->nic->bus_attr->bus_type == FI_BUS_PCI &&
                cur->nic->bus_attr->attr.pci.domain_id != FI_ADDR_UNSPEC) {
                char pcie_addr[32];
                snprintf(pcie_addr,
                         sizeof(pcie_addr),
                         "%x:%02x:%02x.%x",
                         cur->nic->bus_attr->attr.pci.domain_id,
                         cur->nic->bus_attr->attr.pci.bus_id,
                         cur->nic->bus_attr->attr.pci.device_id,
                         cur->nic->bus_attr->attr.pci.function_id);

                std::string pcie_address = pcie_addr;
                pcie_to_libfabric_map[pcie_address] = libfabric_name;
                libfabric_to_pcie_map[libfabric_name] = pcie_address;

                // save also speed for rail selection policy
                size_t nic_speed = 0;
                if (cur->nic->link_attr != nullptr) {
                    nic_speed = cur->nic->link_attr->speed;
                } else {
                    NIXL_WARN << "Could not get NIC link speed for device " << libfabric_name
                              << " at PCIe address " << pcie_addr << " (link_attr is null)";
                }
                nic_speed_map[pcie_addr] = nic_speed;

                NIXL_TRACE << "Mapped PCIe " << pcie_address << " → Libfabric " << libfabric_name
                           << " (provider=" << provider_name << ", NIC link speed: " << nic_speed
                           << ")";
            }
        }
    }

    fi_freeinfo(info);
    fi_freeinfo(hints);
    NIXL_TRACE << "Built PCIe to Libfabric mapping for " << pcie_to_libfabric_map.size()
               << " devices using provider " << provider_name;
    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricTopology::buildAccelToEfaMapping() {
    pci_to_efa_devices.clear();
    // Implement NIXL's topology-aware accelerator-EFA grouping algorithm
    nixl_status_t status = buildTopologyAwareGrouping();
    if (status != NIXL_SUCCESS) {
        NIXL_WARN << "Topology-aware grouping failed, using fallback to use all available devices";
        return buildFallbackMapping();
    }

    NIXL_TRACE << "Built PCI→EFA mapping for " << pci_to_efa_devices.size()
               << " accelerators using topology-aware algorithm";

    return NIXL_SUCCESS;
}

nixl_status_t
nixlLibfabricTopology::buildTopologyAwareGrouping() {
    // Step 1: Build NIC info structures by correlating libfabric with hwloc
    std::vector<NicInfo> discovered_nics;
    std::vector<AccelInfo> discovered_accel;
    // the nic info map is already populated, so just use its mapped values
    for (const auto &entry : nic_info_map) {
        discovered_nics.push_back(entry.second);
    }

    // Step 2: Discover accelerators (NVIDIA and AMD)
    hwloc_obj_t pci_obj = nullptr;
    while ((pci_obj = hwloc_get_next_pcidev(hwloc_topology, pci_obj)) != nullptr) {
        if (isNvidiaAccel(pci_obj) || isAmdAccel(pci_obj)) {
            AccelInfo accel;
            accel.hwloc_node = pci_obj;
            accel.domain_id = pci_obj->attr->pcidev.domain;
            accel.bus_id = pci_obj->attr->pcidev.bus;
            accel.device_id = pci_obj->attr->pcidev.dev;
            accel.function_id = pci_obj->attr->pcidev.func;
            discovered_accel.push_back(accel);
        }
    }

    NIXL_TRACE << "Discovered " << discovered_nics.size() << " NICs and " << discovered_accel.size()
               << " accelerators for grouping";

    if (discovered_nics.empty() || discovered_accel.empty()) {
        NIXL_WARN << "No NICs or accelerators found for grouping";
        return NIXL_ERR_BACKEND;
    }
    // Step 3: Implement NIXL's topology-aware grouping algorithm
    std::vector<NicGroup> nic_groups;
    nixl_status_t status = groupNicsWithAccel(discovered_nics, discovered_accel, nic_groups);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    // Step 4: Convert groups to Accelerator→EFA mapping
    std::set<std::string> judged_nics;
    for (size_t group_idx = 0; group_idx < nic_groups.size(); ++group_idx) {
        const auto &group = nic_groups[group_idx];
        if (group.has_accel) {
            std::vector<std::string> accel_efa_devices;
            for (const auto &nic : group.nics) {
                accel_efa_devices.push_back(nic.libfabric_name);
                // The verdict follows where this NIC and the group's accelerator meet, and a
                // NIC shared by several accelerators keeps true only when every pairing does.
                // The groups hold copies of the NicInfo values, so the answer goes on the map
                // entry.
                auto nic_itr = nic_info_map.find(nic.libfabric_name);
                if (nic_itr != nic_info_map.end()) {
                    hwloc_obj_t meeting = nullptr;
                    pathDistance(group.closest_accel.hwloc_node, nic.hwloc_node, &meeting);
                    const bool via_switch = isPcieSwitch(meeting);
                    bool &verdict = nic_itr->second.accel_via_pcie_switch;
                    verdict = judged_nics.insert(nic.libfabric_name).second ? via_switch :
                                                                              verdict && via_switch;
                }
            }
            // Find accelerator index in our discovered accelerators list
            int accel_index = -1;
            for (size_t i = 0; i < discovered_accel.size(); ++i) {
                const auto &accel = discovered_accel[i];
                if (accel.domain_id == group.closest_accel.domain_id &&
                    accel.bus_id == group.closest_accel.bus_id &&
                    accel.device_id == group.closest_accel.device_id &&
                    accel.function_id == group.closest_accel.function_id) {
                    accel_index = static_cast<int>(i);
                    break;
                }
            }

            if (accel_index >= 0) {
                // Store mapping using PCI bus ID as key
                std::string pci_bus_id = getPcieAddressFromHwlocObj(group.closest_accel.hwloc_node);
                pci_to_efa_devices[pci_bus_id] = accel_efa_devices;

                NIXL_TRACE << "PCI " << pci_bus_id << " (Accelerator " << accel_index << ") → "
                           << accel_efa_devices.size() << " EFA devices: [";
                for (size_t i = 0; i < accel_efa_devices.size(); ++i) {
                    if (i > 0) {
                        NIXL_TRACE << ", ";
                    }
                    NIXL_TRACE << accel_efa_devices[i];
                }
                NIXL_TRACE << "]";
            }
        }
    }

    // Report the PCIe-path verdict per device, so a plugin init states which devices need
    // the PCIe (BAR1) dmabuf mapping.
    size_t pcie_path_nic_count = 0;
    for (const auto &entry : nic_info_map) {
        const bool pcie_mapping = entry.second.accel_via_pcie_switch;
        if (pcie_mapping) {
            pcie_path_nic_count++;
        }
        NIXL_DEBUG << "Device " << entry.first << " reaches its closest accelerator "
                   << (pcie_mapping ? "through a PCIe switch" : "through the host");
    }
    NIXL_INFO << "GPU dmabuf mapping: " << pcie_path_nic_count << " of " << nic_info_map.size()
              << " device(s) reach their accelerator through a PCIe switch";

    return NIXL_SUCCESS;
}

bool
nixlLibfabricTopology::isPcieSwitch(hwloc_obj_t obj) {
    return obj != nullptr && obj->type == HWLOC_OBJ_BRIDGE && obj->attr != nullptr &&
        obj->attr->bridge.upstream_type == HWLOC_OBJ_BRIDGE_PCI;
}

bool
nixlLibfabricTopology::nicSharesPcieSwitchWithAccel(const std::string &efa_device) const {
    const auto itr = nic_info_map.find(efa_device);
    if (itr == nic_info_map.end()) {
        NIXL_DEBUG << "No NIC info for EFA device " << efa_device
                   << "; reporting no PCIe path to an accelerator";
        return false;
    }

    return itr->second.accel_via_pcie_switch;
}

void
nixlLibfabricTopology::buildNicInfoMap() {
    // Build NIC info structures by correlating libfabric with hwloc
    // Discover NICs by correlating libfabric devices with hwloc objects
    for (const auto &pair : pcie_to_libfabric_map) {
        // parse PCIe address from string
        const std::string &pcie_addr = pair.first;
        const std::string &libfabric_name = pair.second;

        // Parse PCIe address
        uint16_t domain_id;
        uint8_t bus_id, device_id, function_id;
        if (sscanf(pcie_addr.c_str(),
                   "%hx:%hhx:%hhx.%hhx",
                   &domain_id,
                   &bus_id,
                   &device_id,
                   &function_id) != 4) {
            NIXL_WARN << "Failed to parse PCIe address: " << pcie_addr;
            continue;
        }

        // Find corresponding hwloc object
        hwloc_obj_t hwloc_node =
            hwloc_get_pcidev_by_busid(hwloc_topology, domain_id, bus_id, device_id, function_id);

        if (hwloc_node) {
            NicInfo nic;
            collectNicInfo(nic,
                           libfabric_name,
                           pcie_addr,
                           hwloc_node,
                           domain_id,
                           bus_id,
                           device_id,
                           function_id);
            NIXL_TRACE << "Correlated NIC: " << pcie_addr << " → " << libfabric_name;
        } else {
            NIXL_WARN << "Could not find hwloc object for PCIe address: " << pcie_addr;
        }
    }

    groupPhysicalNics();
    selectNics();

    // now compute the capacity limit of each NUMA node and some other topology metrics
    markNumaNearestNics();
    buildNumaSpeedMap();
    calcAvgNumaNodeBandwidth();
    calcAvgNicBandwidth();
    calcAvgNicUpstreamBandwidth();
}

nixl_status_t
nixlLibfabricTopology::buildFallbackMapping() {
    // Fallback: if specific mapping failed, use simple approach
    // We can't build PCI-based mapping without topology, so just return success
    // getEfaDevicesForPci() will return all_devices when no mapping is found
    NIXL_WARN << "Using fallback: all accelerators will use all available EFA devices";
    return NIXL_SUCCESS;
}

// hwloc helper methods
std::string
nixlLibfabricTopology::getPcieAddressFromHwlocPcidev(
    const hwloc_obj_attr_u::hwloc_pcidev_attr_s &pcidev) const {
    char pcie_addr[32];
    snprintf(pcie_addr,
             sizeof(pcie_addr),
             "%x:%02x:%02x.%x",
             pcidev.domain,
             pcidev.bus,
             pcidev.dev,
             pcidev.func);
    return std::string(pcie_addr);
}

std::string
nixlLibfabricTopology::getPcieAddressFromHwlocObj(hwloc_obj_t obj) const {
    if (!obj || obj->type != HWLOC_OBJ_PCI_DEVICE) {
        return "";
    }
    return getPcieAddressFromHwlocPcidev(obj->attr->pcidev);
}

bool
nixlLibfabricTopology::isNvidiaAccel(hwloc_obj_t obj) const {
    if (!obj || obj->type != HWLOC_OBJ_PCI_DEVICE) {
        return false;
    }
    // NVIDIA vendor ID is 0x10de
    if (obj->attr->pcidev.vendor_id != 0x10de) {
        return false;
    }
    // Only count devices with GPU class (0x300-0x3ff for display controllers)
    // Class 0x302 is 3D controller (GPU), 0x680 is other devices (network, etc.)
    uint16_t class_id = obj->attr->pcidev.class_id;
    return (class_id >= 0x300 && class_id < 0x400);
}

bool
nixlLibfabricTopology::isNeuronAccel(hwloc_obj_t obj) const {
    if (!obj || obj->type != HWLOC_OBJ_PCI_DEVICE) {
        return false;
    }
    // Amazon vendor ID is 0x1d0f
    if (obj->attr->pcidev.vendor_id != 0x1d0f) {
        return false;
    }
    static const uint16_t NEURON_DEVICE_IDS[] = {
        0x7264, // INF2
        0x7164, // TRN1
        0x7364, // TRN2
        0x7564, // TRN3_DEVICE_0
        0x7565, // TRN3_DEVICE_1
    };
    return std::find(std::begin(NEURON_DEVICE_IDS),
                     std::end(NEURON_DEVICE_IDS),
                     obj->attr->pcidev.device_id) != std::end(NEURON_DEVICE_IDS);
}

bool
nixlLibfabricTopology::isAmdAccel(hwloc_obj_t obj) const {
    if (!obj || obj->type != HWLOC_OBJ_PCI_DEVICE) {
        return false;
    }
    // AMD vendor ID is 0x1002
    if (obj->attr->pcidev.vendor_id != 0x1002) {
        return false;
    }
    // Only count devices with GPU class (0x300-0x3ff for display controllers)
    // Class 0x302 is 3D controller (GPU), 0x680 is other devices (network, etc.)
    // MI300X uses class 0x1200 (Processing accelerators), consumer GPUs use 0x300-0x3ff
    uint16_t class_id = obj->attr->pcidev.class_id;
    return (class_id >= 0x300 && class_id < 0x400) || (class_id >= 0x1200 && class_id < 0x1300);
}

size_t
nixlLibfabricTopology::getPcieDevSpeed(const std::string &pcie_addr) {
    size_t speed = 0;
    std::unordered_map<std::string, size_t>::const_iterator itr = nic_speed_map.find(pcie_addr);
    if (itr != nic_speed_map.end()) {
        // convert from bits per second to Gbps (decimal, as multiple of 10^9)
        speed = itr->second / NIXL_LIBFABRIC_GIGA;
        NIXL_DEBUG << "Found speed for NIC at PCIe address " << pcie_addr << ": " << speed
                   << " (Gbps)";
    } else {
        NIXL_WARN << "Could not verify speed of NIC at PCIe address " << pcie_addr;
    }
    return speed;
}

uint16_t
nixlLibfabricTopology::getPcieDevNumaNodeId(hwloc_obj_t obj, const std::string &pcie_addr) {
    // get numa node id closest to NIC, if there is more than one, then choose the first
    // first prepare a location object with the PCIe device object
    uint16_t numa_id = INVALID_NUMA_NODE_ID;
    hwloc_location location = {};
    location.type = HWLOC_LOCATION_TYPE_OBJECT;
    location.location.object = obj;

    // request for at most one NUMA node in response
    // NOTE: flags (last parameter) is passed in as zero for exact match of CPU-set in non-I/O
    // parent node
    unsigned int node_count = 1;
    hwloc_obj_t node_obj = nullptr;
    int res = hwloc_get_local_numanode_objs(hwloc_topology, &location, &node_count, &node_obj, 0);
    if (res != 0) {
        NIXL_ERROR << "Failed to identify the NUMA node closest to NIC PCIe device at address "
                   << pcie_addr << ", error code: " << res;
        return INVALID_NUMA_NODE_ID;
    }
    if (node_count == 0) {
        // this is possible in some instance types (e.g. g5.48xl), so we issue info here
        NIXL_DEBUG << "NIC PCIe device at address " << pcie_addr
                   << " is not associated with a NUMA node";
        return INVALID_NUMA_NODE_ID;
    }
    if (node_count > 1) {
        // highly unlikely, but we are better off checking
        NIXL_ERROR << "Failed to identify the NUMA node closest to NIC PCIe device at address "
                   << pcie_addr
                   << ": invalid node count returned (requesting at most 1, instead got "
                   << node_count << ")";
        return INVALID_NUMA_NODE_ID;
    }
    assert(node_count == 1);
    if (node_obj == nullptr) {
        NIXL_ERROR << "Failed to identify the NUMA node closest to NIC PCIe device at address "
                   << pcie_addr << ": NUMA hwloc object returned null";
        return INVALID_NUMA_NODE_ID;
    }

    // os_index is enough (no need to check in nodeset bitset)
    unsigned numa_id_unsigned = node_obj->os_index;
    NIXL_DEBUG << "NIC at PCIe address " << pcie_addr << " is closest to NUMA node "
               << numa_id_unsigned << " (by os_index)";

    // sanity check
    int max_node = -1;
    if (!LibfabricUtils::getMaxNumaNode(max_node)) {
        return INVALID_NUMA_NODE_ID;
    }
    if (numa_id_unsigned > (unsigned)max_node) {
        NIXL_ERROR << "Failed to identify the NUMA node closest to NIC PCIe device at address "
                   << pcie_addr << ": NUMA node ID " << numa_id_unsigned
                   << " is out of range (max: " << max_node << ")";
        return INVALID_NUMA_NODE_ID;
    }

    // NOTE: we are NOT checking that the returned node id is found in the allowed nodes as reported
    // by numa_get_mems_allowed(), assuming that hwloc already ensures that (since it uses libnuma)

    // check the unsigned numa id fits in uint16_t, so we can cast safely
    if (numa_id_unsigned > UINT16_MAX) {
        NIXL_ERROR << "NUMA node ID " << numa_id_unsigned << " is out of range";
        return INVALID_NUMA_NODE_ID;
    }
    numa_id = static_cast<uint16_t>(numa_id_unsigned);
    return numa_id;
}

bool
nixlLibfabricTopology::getPcieDevParentSwitchData(hwloc_obj_t obj,
                                                  const std::string &pcie_addr,
                                                  uint16_t &domain,
                                                  uint8_t &bus_id,
                                                  size_t &link_speed) {
    bool found = false;
    float topmost_speed = 0.0f;
    if (obj != nullptr) {
        hwloc_obj_t itr = obj->parent;
        while (itr != nullptr) {
            if (itr->type == HWLOC_OBJ_BRIDGE) {
                if (itr->attr->bridge.upstream_type == HWLOC_OBJ_BRIDGE_PCI &&
                    itr->attr->bridge.upstream.pci.linkspeed != 0.0f) {
                    domain = itr->attr->bridge.upstream.pci.domain;
                    bus_id = itr->attr->bridge.upstream.pci.bus;
                    topmost_speed = itr->attr->bridge.upstream.pci.linkspeed;
                    found = true;
                }
            }
            itr = itr->parent;
        }
    }

    // round up result, we don't want to leave unused capacity
    link_speed = (size_t)(std::ceil(topmost_speed * 8.0f));
    return found;
}

void
nixlLibfabricTopology::collectNicInfo(NicInfo &nic,
                                      const std::string &name,
                                      const std::string &pcie_addr,
                                      hwloc_obj_t hwloc_node,
                                      uint16_t domain_id,
                                      uint8_t bus_id,
                                      uint8_t device_id,
                                      uint8_t function_id) {

    nic.libfabric_name = name;
    nic.hwloc_node = hwloc_node;
    nic.line_speed = getPcieDevSpeed(pcie_addr);
    // NOTE: upstream link speed is given in decimal GB/s (i.e. multiple of 10^9) as float,
    // so we convert it to size_t decimal Gbps
    nic.upstream_link_speed = (size_t)(hwloc_node->attr->pcidev.linkspeed * 8.0f);
    nic.numa_node_id = getPcieDevNumaNodeId(hwloc_node, pcie_addr);
    nic.domain_id = domain_id;
    nic.bus_id = bus_id;
    nic.device_id = device_id;
    nic.function_id = function_id;
    // Filled in by buildTopologyAwareGrouping() once NIC/accelerator grouping runs.
    nic.accel_via_pcie_switch = false;
    // Cleared by markNumaNearestNics() once NUMA node distances are known.
    nic.numa_nearest = true;
    // Set by groupPhysicalNics() once every device is known.
    nic.physical_nic = name;
    if (!getPcieDevParentSwitchData(hwloc_node,
                                    pcie_addr,
                                    nic.parent_switch_domain,
                                    nic.parent_switch_bus_id,
                                    nic.parent_switch_link_speed)) {
        NIXL_TRACE << "Could not locate parent PCIe bridge/switch of NIC " << name;
        nic.parent_switch_domain = UINT16_MAX;
        nic.parent_switch_bus_id = UINT8_MAX;
    }
    nic_info_map.insert(NicInfoMap::value_type(name, nic));
    NIXL_DEBUG << "EFA device " << name << " mapped to NUMA node " << nic.numa_node_id
               << " (PCIe address " << pcie_addr << ", speed: " << nic.line_speed
               << " Gbps, upstream link speed: " << nic.upstream_link_speed
               << " Gbps, parent switch domain/bus-id: " << nic.parent_switch_domain << "/"
               << nic.parent_switch_bus_id << ")";
}

void
nixlLibfabricTopology::buildNumaSpeedMap() {
    // build the NUMA bandwidth limit map
    // traverse from each NIC to its topmost parent bridge object and record link info
    // finally use the link info to compute bandwidth limit per NUMA node

    // since topmost links may repeat themselves a few times (when traversing upwards from NICs), we
    // need to record each switch only once (by link bus id).
    // so we maintain a map of link bus id and corresponding switch speed and associated NUMA node

    // map from <domain, bus> to <link speed, NUMA node id>
    typedef std::unordered_map<std::pair<uint16_t, uint8_t>,
                               std::pair<float, uint16_t>,
                               pair_hash<uint16_t, uint8_t>>
        LinkSpeedMap;
    LinkSpeedMap link_speed_map;

    uint16_t max_node_id = 0;
    for (const auto &entry : nic_info_map) {
        const NicInfo &nic_info = entry.second;
        if (nic_info.numa_node_id == INVALID_NUMA_NODE_ID) {
            NIXL_TRACE << "NIC " << nic_info.libfabric_name
                       << " is not associated with a NUMA node and therefore will not be taken "
                          "into consideration for DRAM_SEG NUMA-aware rail selection";
            continue;
        }
        if (!nic_info.numa_nearest) {
            NIXL_TRACE << "NIC " << nic_info.libfabric_name << " is farther from NUMA node "
                       << nic_info.numa_node_id << " than another NIC and adds nothing to its "
                       << "DRAM_SEG capacity";
            continue;
        }
        max_node_id = std::max(max_node_id, nic_info.numa_node_id);

        hwloc_obj_t hwloc_node = hwloc_get_pcidev_by_busid(hwloc_topology,
                                                           nic_info.domain_id,
                                                           nic_info.bus_id,
                                                           nic_info.device_id,
                                                           nic_info.function_id);
        if (hwloc_node != nullptr) {
            NIXL_DEBUG << "Bridge info for NIC " << nic_info.libfabric_name << ":";
            hwloc_obj_t itr = hwloc_node->parent;
            float topmost_speed = 0.0f;
            uint16_t topmost_domain = UINT16_MAX;
            uint8_t topmost_bus_id = UINT8_MAX;
            while (itr != nullptr) {
                if (itr->type == HWLOC_OBJ_BRIDGE) {
                    // print info
                    std::string up_pcie_addr =
                        getPcieAddressFromHwlocPcidev(itr->attr->bridge.upstream.pci);
                    char down_pcie_addr[32];
                    snprintf(down_pcie_addr,
                             sizeof(down_pcie_addr),
                             "%x:%02x:%02x",
                             itr->attr->bridge.downstream.pci.domain,
                             itr->attr->bridge.downstream.pci.secondary_bus,
                             itr->attr->bridge.downstream.pci.subordinate_bus);

                    NIXL_DEBUG << "Inspecting PCIe bridge " << itr->name
                               << " addr [up: " << up_pcie_addr << ", down: " << down_pcie_addr
                               << "] with speed " << itr->attr->bridge.upstream.pci.linkspeed
                               << ", upstream type: " << itr->attr->bridge.upstream_type
                               << ", downstream type: " << itr->attr->bridge.downstream_type;
                    if (itr->attr->bridge.upstream_type == HWLOC_OBJ_BRIDGE_PCI &&
                        itr->attr->bridge.upstream.pci.linkspeed != 0.0f) {
                        topmost_speed = itr->attr->bridge.upstream.pci.linkspeed;
                        topmost_domain = itr->attr->bridge.upstream.pci.domain;
                        topmost_bus_id = itr->attr->bridge.upstream.pci.bus;
                    }
                }
                itr = itr->parent;
            }

            if (topmost_speed != 0.0f) {
                // NOTE: the topmost switch may appear several time, each time arriving from a
                // different NIC, and we expect to find the same NUMA node id
                uint16_t numa_node_id = nic_info.numa_node_id;
                assert(numa_node_id != INVALID_NUMA_NODE_ID);
                std::pair<LinkSpeedMap::iterator, bool> pairib =
                    link_speed_map.insert(LinkSpeedMap::value_type({topmost_domain, topmost_bus_id},
                                                                   {topmost_speed, numa_node_id}));
                if (!pairib.second) {
                    // entry already exists, let's just verify it has the same NUMA node id
                    // (otherwise we are probably completely off here, or there is HW issue)
                    if (pairib.first->second.second != numa_node_id) {
                        NIXL_WARN << "Invalid NUMA node id " << numa_node_id << " for link bus "
                                  << std::hex << static_cast<uint32_t>(topmost_bus_id) << std::dec
                                  << ", expecting instead " << pairib.first->second.second
                                  << ", entry will be ignored (sub-optimal DRAM performance may be "
                                     "observed)";
                    }
                } else {
                    NIXL_DEBUG << "Recording link bus " << std::hex
                               << static_cast<uint32_t>(topmost_bus_id) << std::dec << " speed "
                               << topmost_speed << " GB/s to capacity of NUMA node "
                               << numa_node_id;
                }
            }
        }
    }

    // if nothing usable was found then stop
    // (usable means a NIC with parent switch having non-zero link speed)
    if (link_speed_map.empty()) {
        NIXL_TRACE
            << "Could not find any NIC connected to a PCIe switch, NIC speed map building aborted";
        return;
    }

    // now we process the link speed map and accumulate per NUMA node
    numa_speed_map.resize(max_node_id + 1, 0);
    for (const auto &entry : link_speed_map) {
        float topmost_speed = entry.second.first;
        uint16_t numa_node_id = entry.second.second;
        if (numa_node_id != INVALID_NUMA_NODE_ID) {
            // convert from GB/s to Gbps
            size_t speed_gbps = (size_t)(std::ceil(topmost_speed * 8.0f));
            numa_speed_map[numa_node_id] += speed_gbps;
            NIXL_DEBUG << "Adding link speed " << speed_gbps << " Gbps to capacity of NUMA node "
                       << numa_node_id;
        }
    }
    for (size_t i = 0; i < numa_speed_map.size(); ++i) {
        NIXL_DEBUG << "NUMA node " << i << " capacity is " << numa_speed_map[i]
                   << " Gbps, by topmost PCIe brdige/switch link speed";
    }
}

void
nixlLibfabricTopology::calcAvgNumaNodeBandwidth() {
    // calculate average NUMA node capacity, and print warning if not the same on all nodes
    size_t speed_count = numa_speed_map.size();
    if (speed_count == 0) {
        // return early (avoid division by zero)
        avg_numa_speed = 0;
        return;
    }
    bool speed_uniform = true;
    size_t speed = 0;
    bool speed_valid = false;
    size_t total_speed = 0;
    for (size_t i = 0; i < speed_count; ++i) {
        size_t curr_speed = numa_speed_map[i];
        if (!speed_valid) {
            speed = curr_speed;
            speed_valid = true;
        }
        NIXL_TRACE << "NUMA node " << i << " PCIe link capacity: " << curr_speed << " (Gbps)";
        if (curr_speed != speed) {
            NIXL_WARN << "Non-uniform NUMA node " << i << " PCIe capacity: " << curr_speed
                      << " Gbps (expected " << speed << " Gbps)";
            speed_uniform = false;
        }
        total_speed += curr_speed;
    }
    if (speed_uniform) {
        avg_numa_speed = speed;
        NIXL_DEBUG << "NUMA PCIe capacity is uniform across all nodes with link bandwidth: "
                   << avg_numa_speed << " Gbps";
    } else {
        avg_numa_speed = total_speed / speed_count;
        NIXL_WARN
            << "NUMA PCIe capacity is non-uniform across all nodes with average link bandwidth: "
            << avg_numa_speed << " Gbps, rail selection policy may be sub-optimal";
    }
}

void
nixlLibfabricTopology::calcAvgNicBandwidth() {
    // calculate average NIC bandwidth, and print warning if any NIC has a different bandwidth
    if (nic_info_map.empty()) {
        // return early (avoid division by zero)
        avg_nic_speed = 0;
        return;
    }
    bool speed_uniform = true;
    size_t speed = 0;
    bool speed_valid = false;
    size_t total_speed = 0;
    for (const auto &entry : nic_info_map) {
        size_t curr_speed = entry.second.line_speed;
        if (!speed_valid) {
            speed = curr_speed;
            speed_valid = true;
        }
        if (curr_speed != speed) {
            NIXL_WARN << "Non-uniform NIC " << entry.first << " speed: " << curr_speed
                      << " Gbps, expecting " << speed << " Gbps";
            speed_uniform = false;
        }
        total_speed += curr_speed;
    }
    if (speed_uniform) {
        avg_nic_speed = speed;
        NIXL_DEBUG << "NIC bandwidth is uniform across all PCIe devices with bandwidth: "
                   << avg_nic_speed << " Gbps";
    } else {
        avg_nic_speed = total_speed / nic_info_map.size();
        NIXL_WARN << "NIC bandwidth is non-uniform across all PCIe devices with average bandwidth: "
                  << avg_nic_speed << " Gbps, rail selection policy may be sub-optimal";
    }
}

void
nixlLibfabricTopology::calcAvgNicUpstreamBandwidth() {
    // calculate average NIC bandwidth, and print warning if any NIC has a different bandwidth
    if (nic_info_map.empty()) {
        // return early (avoid division by zero)
        avg_nic_upstream_speed = 0;
        return;
    }
    bool speed_uniform = true;
    size_t speed = 0;
    bool speed_valid = false;
    size_t total_speed = 0;
    // count only the NICs that make up NUMA node capacity (at least one is always kept)
    size_t nic_count = 0;
    for (const auto &entry : nic_info_map) {
        if (!entry.second.numa_nearest) {
            continue;
        }
        ++nic_count;
        size_t curr_speed = entry.second.upstream_link_speed;
        if (!speed_valid) {
            speed = curr_speed;
            speed_valid = true;
        }
        if (curr_speed != speed) {
            NIXL_WARN << "Non-uniform NIC " << entry.first << " upstream link speed: " << curr_speed
                      << " Gbps, expecting " << speed << " Gbps";
            speed_uniform = false;
        }
        total_speed += curr_speed;
    }
    if (speed_uniform) {
        avg_nic_upstream_speed = speed;
        NIXL_DEBUG
            << "NIC upstream link bandwidth is uniform across all PCIe devices with bandwidth: "
            << avg_nic_upstream_speed << " Gbps";
    } else {
        avg_nic_upstream_speed = total_speed / nic_count;
        NIXL_WARN << "NIC upstream link bandwidth is non-uniform across all PCIe devices with "
                     "average bandwidth: "
                  << avg_nic_upstream_speed << " Gbps, rail selection policy may be sub-optimal";
    }
}

namespace {
// An object that adds to a path's distance when the path crosses it: a PCIe bridge, or a
// CPU package, group or die.
bool
countsTowardDistance(hwloc_obj_t obj) {
    switch (obj->type) {
    case HWLOC_OBJ_BRIDGE:
    case HWLOC_OBJ_PACKAGE:
    case HWLOC_OBJ_GROUP:
    case HWLOC_OBJ_DIE:
        return true;
    default:
        return false;
    }
}

// Speed in GB/s of the PCIe link above obj, 0 when obj is not on one or the speed is unknown.
float
linkSpeed(hwloc_obj_t obj) {
    if (obj->type == HWLOC_OBJ_PCI_DEVICE && obj->attr != nullptr) {
        return obj->attr->pcidev.linkspeed;
    }
    if (obj->type == HWLOC_OBJ_BRIDGE && obj->attr != nullptr &&
        obj->attr->bridge.upstream_type == HWLOC_OBJ_BRIDGE_PCI) {
        return obj->attr->bridge.upstream.pci.linkspeed;
    }
    return 0.0f;
}

// NodeGUID that hwloc reports on an OS device of a PCI device, 0 when there is none.
uint64_t
nodeGuid(hwloc_obj_t pci) {
    for (hwloc_obj_t child = pci->io_first_child; child != nullptr; child = child->next_sibling) {
        const char *value = child->type == HWLOC_OBJ_OS_DEVICE ?
            hwloc_obj_get_info_by_name(child, "NodeGUID") :
            nullptr;
        unsigned int part[4];
        if (value != nullptr &&
            sscanf(value, "%4x:%4x:%4x:%4x", &part[0], &part[1], &part[2], &part[3]) == 4) {
            return (uint64_t(part[0]) << 48) | (uint64_t(part[1]) << 32) |
                (uint64_t(part[2]) << 16) | uint64_t(part[3]);
        }
    }
    return 0;
}

// PCIe bus order of two NICs.
const auto bus_order = [](const auto *a, const auto *b) {
    return std::tie(a->domain_id, a->bus_id, a->device_id, a->function_id) <
        std::tie(b->domain_id, b->bus_id, b->device_id, b->function_id);
};
} // namespace

int
nixlLibfabricTopology::pathDistance(hwloc_obj_t from, hwloc_obj_t to, hwloc_obj_t *meeting) {
    if (from == nullptr || to == nullptr) {
        return -1;
    }
    std::vector<hwloc_obj_t> from_path;
    for (hwloc_obj_t obj = from; obj != nullptr; obj = obj->parent) {
        from_path.push_back(obj);
    }
    int to_distance = 0;
    for (hwloc_obj_t obj = to; obj != nullptr; obj = obj->parent) {
        const auto meet = std::find(from_path.begin(), from_path.end(), obj);
        if (meet != from_path.end()) {
            if (meeting != nullptr) {
                *meeting = obj;
            }
            const auto from_distance = meet == from_path.begin() ?
                0 :
                std::count_if(from_path.begin() + 1, meet, countsTowardDistance);
            return static_cast<int>(from_distance) + to_distance;
        }
        if (obj != to && countsTowardDistance(obj)) {
            ++to_distance;
        }
    }
    return -1;
}

float
nixlLibfabricTopology::pathBottleneck(hwloc_obj_t from, hwloc_obj_t to) {
    hwloc_obj_t meeting = nullptr;
    if (pathDistance(from, to, &meeting) < 0) {
        return 0.0f;
    }
    float slowest = 0.0f;
    for (hwloc_obj_t end : {from, to}) {
        for (hwloc_obj_t obj = end; obj != meeting; obj = obj->parent) {
            const float speed = linkSpeed(obj);
            if (speed > 0.0f && (slowest == 0.0f || speed < slowest)) {
                slowest = speed;
            }
        }
    }
    return slowest;
}

const nixlLibfabricTopology::NicInfo *
nixlLibfabricTopology::fastestFunction(hwloc_obj_t source,
                                       const std::vector<const NicInfo *> &functions) {
    const NicInfo *fastest = nullptr;
    float fastest_speed = 0.0f;
    int fastest_distance = 0;
    for (const NicInfo *nic : functions) {
        const float speed = pathBottleneck(source, nic->hwloc_node);
        const int found = pathDistance(source, nic->hwloc_node);
        const int distance = found < 0 ? INT_MAX : found;
        if (fastest == nullptr || speed > fastest_speed ||
            (speed == fastest_speed &&
             (distance < fastest_distance ||
              (distance == fastest_distance && bus_order(nic, fastest))))) {
            fastest = nic;
            fastest_speed = speed;
            fastest_distance = distance;
        }
    }
    return fastest;
}

void
nixlLibfabricTopology::groupPhysicalNics() {
    // EFA devices by NodeGUID low 32 bits with bit 0 cleared
    std::map<uint32_t, std::vector<std::pair<NicInfo *, uint64_t>>> by_key;
    for (auto &entry : nic_info_map) {
        NicInfo &nic = entry.second;
        if (nic.hwloc_node->attr->pcidev.vendor_id != 0x1d0f) {
            continue;
        }
        const uint64_t guid = nodeGuid(nic.hwloc_node);
        if (guid != 0) {
            by_key[static_cast<uint32_t>(guid) & ~1u].emplace_back(&nic, guid);
        }
    }
    for (auto &[key, functions] : by_key) {
        if (functions.size() != 2 ||
            ((functions[0].second ^ functions[1].second) & 0xffffffff) != 1) {
            continue;
        }
        NicInfo *first = functions[0].first;
        NicInfo *second = functions[1].first;
        if (bus_order(second, first)) {
            std::swap(first, second);
        }
        second->physical_nic = first->libfabric_name;
        NIXL_INFO << "EFA devices " << first->libfabric_name << " and " << second->libfabric_name
                  << " are PCI functions of one NIC";
    }
}

void
nixlLibfabricTopology::selectNics() {
    const bool set_by_user = nics_set_;
    if (provider_name != "efa") {
        if (set_by_user) {
            NIXL_WARN << "nics=" << nics_ << " applies to EFA devices only; ignored for provider "
                      << provider_name;
        }
        return;
    }
    if (nics_ != "rdma" && nics_ != "converged") {
        if (set_by_user) {
            NIXL_WARN << "Unknown nics value \"" << nics_
                      << "\"; expected rdma|converged. Falling back to rdma.";
        }
        nics_ = "rdma";
    }
    // A first grouping pass tells the two kinds apart: the devices it maps to an accelerator
    // are RDMA devices, and the rest converged ones. discoverTopology() groups the
    // devices that stay.
    if ((num_nvidia_accel == 0 && num_amd_accel == 0) || buildAccelToEfaMapping() != NIXL_SUCCESS ||
        pci_to_efa_devices.empty()) {
        if (set_by_user) {
            NIXL_WARN << "nics=" << nics_ << " needs NVIDIA or AMD accelerators mapped to EFA "
                      << "devices. Using every EFA device.";
        }
        return;
    }
    // the NICs, by NicInfo::physical_nic, with a function grouping maps to an accelerator
    std::set<std::string> rdma_nics;
    for (const auto &entry : pci_to_efa_devices) {
        for (const auto &name : entry.second) {
            rdma_nics.insert(nic_info_map.at(name).physical_nic);
        }
    }
    const bool keep_rdma = nics_ == "rdma";
    // A device without NIC info (no hwloc object) cannot be classified, and stays.
    std::vector<std::string> left_out;
    for (const auto &entry : nic_info_map) {
        if ((rdma_nics.count(entry.second.physical_nic) != 0) != keep_rdma) {
            left_out.push_back(entry.first);
        }
    }
    if (left_out.size() == nic_info_map.size()) {
        NIXL_WARN << "No converged EFA device found; nics=converged uses the RDMA devices";
        return;
    }
    for (const auto &name : left_out) {
        NIXL_INFO << "EFA device " << name << " is " << (keep_rdma ? "a converged" : "an RDMA")
                  << " device, left out by nics=" << nics_;
        const auto pcie = libfabric_to_pcie_map.find(name);
        if (pcie != libfabric_to_pcie_map.end()) {
            pcie_to_libfabric_map.erase(pcie->second);
            nic_speed_map.erase(pcie->second);
            libfabric_to_pcie_map.erase(pcie);
        }
        nic_info_map.erase(name);
        all_devices.erase(std::remove(all_devices.begin(), all_devices.end(), name),
                          all_devices.end());
    }
    num_devices = all_devices.size();
}

void
nixlLibfabricTopology::markNumaNearestNics() {
    // The functions of each NIC on each NUMA node, and the distance of the NIC: that of its
    // nearest function
    struct NumaNic {
        int distance;
        std::vector<NicInfo *> functions;
    };

    std::map<std::pair<uint16_t, std::string>, NumaNic> numa_nics;
    std::unordered_map<uint16_t, int> shortest;
    for (auto &entry : nic_info_map) {
        NicInfo &nic = entry.second;
        if (nic.numa_node_id == INVALID_NUMA_NODE_ID) {
            continue;
        }
        const int distance = pathDistance(
            hwloc_get_numanode_obj_by_os_index(hwloc_topology, nic.numa_node_id), nic.hwloc_node);
        if (distance < 0) {
            continue;
        }
        NumaNic &numa_nic =
            numa_nics.try_emplace({nic.numa_node_id, nic.physical_nic}, NumaNic{distance, {}})
                .first->second;
        numa_nic.distance = std::min(numa_nic.distance, distance);
        numa_nic.functions.push_back(&nic);
        auto itr = shortest.emplace(nic.numa_node_id, distance).first;
        itr->second = std::min(itr->second, distance);
    }
    for (const auto &[key, numa_nic] : numa_nics) {
        const uint16_t numa_node_id = key.first;
        const int nearest = shortest[numa_node_id];
        if (numa_nic.distance > nearest) {
            for (NicInfo *nic : numa_nic.functions) {
                nic->numa_nearest = false;
                NIXL_INFO << "EFA device " << nic->libfabric_name << " is at distance "
                          << numa_nic.distance << " from NUMA node " << numa_node_id
                          << ", farther than its nearest device(s) at distance " << nearest
                          << ", and carries no NUMA-aware DRAM_SEG rails";
            }
            continue;
        }
        if (numa_nic.functions.size() < 2) {
            continue;
        }
        const NicInfo *fastest = fastestFunction(
            hwloc_get_numanode_obj_by_os_index(hwloc_topology, numa_node_id),
            std::vector<const NicInfo *>(numa_nic.functions.begin(), numa_nic.functions.end()));
        for (NicInfo *nic : numa_nic.functions) {
            if (nic != fastest) {
                nic->numa_nearest = false;
                NIXL_INFO << "EFA device " << nic->libfabric_name << " reaches NUMA node "
                          << numa_node_id << " slower than " << fastest->libfabric_name
                          << ", another function of its NIC, and carries no NUMA-aware "
                          << "DRAM_SEG rails";
            }
        }
    }
}

bool
nixlLibfabricTopology::isNumaNearestDevice(const std::string &efa_device) const {
    const auto itr = nic_info_map.find(efa_device);
    return itr == nic_info_map.end() || itr->second.numa_nearest;
}

void
nixlLibfabricTopology::orderUnusedDevicesLast() {
    // grouping fell back to every device, so every device carries data
    if (pci_to_efa_devices.empty()) {
        return;
    }
    std::set<std::string> accel_devices;
    for (const auto &entry : pci_to_efa_devices) {
        accel_devices.insert(entry.second.begin(), entry.second.end());
    }
    const auto first_unused =
        std::stable_partition(all_devices.begin(), all_devices.end(), [&](const std::string &dev) {
            return accel_devices.count(dev) != 0 || isNumaNearestDevice(dev);
        });
    for (auto itr = first_unused; itr != all_devices.end(); ++itr) {
        NIXL_INFO << "EFA device " << *itr << " is nearest to no accelerator or NUMA node, and "
                  << "moves to rail " << (itr - all_devices.begin());
    }
}

nixl_status_t
nixlLibfabricTopology::groupNicsWithAccel(const std::vector<NicInfo> &discovered_nics,
                                          const std::vector<AccelInfo> &discovered_accel,
                                          std::vector<NicGroup> &nic_groups) {
    nic_groups.clear();

    // Sort NICs by bus ID for consistent assignment
    std::vector<NicInfo> nics = discovered_nics;
    std::sort(nics.begin(), nics.end(), [](const NicInfo &a, const NicInfo &b) {
        if (a.bus_id != b.bus_id) {
            return a.bus_id < b.bus_id;
        }
        return a.device_id < b.device_id;
    });

    // The PCI functions of each NIC, by index into nics
    std::vector<std::vector<size_t>> functions;
    std::map<std::string, size_t> nic_index;
    for (size_t i = 0; i < nics.size(); ++i) {
        const auto itr = nic_index.emplace(nics[i].physical_nic, functions.size()).first;
        if (itr->second == functions.size()) {
            functions.emplace_back();
        }
        functions[itr->second].push_back(i);
    }

    // Step 1: Find the nearest NICs of each accelerator by pathDistance(), keyed by NIC index so
    // that accelerators with the same nearest NICs share an entry. A NIC is as near as its
    // nearest function.
    std::map<std::vector<size_t>, std::vector<size_t>> accel_by_nearest;
    for (size_t accel_idx = 0; accel_idx < discovered_accel.size(); ++accel_idx) {
        int shortest = -1;
        std::vector<size_t> nearest;
        for (size_t nic_idx = 0; nic_idx < functions.size(); ++nic_idx) {
            int distance = -1;
            for (size_t function : functions[nic_idx]) {
                const int found =
                    pathDistance(discovered_accel[accel_idx].hwloc_node, nics[function].hwloc_node);
                if (found >= 0 && (distance < 0 || found < distance)) {
                    distance = found;
                }
            }
            if (distance < 0 || (shortest >= 0 && distance > shortest)) {
                continue;
            }
            if (distance != shortest) {
                shortest = distance;
                nearest.clear();
            }
            nearest.push_back(nic_idx);
        }
        if (!nearest.empty()) {
            accel_by_nearest[nearest].push_back(accel_idx);
        }
    }

    // Step 2: Split each set of nearest NICs among its accelerators in bus order, or share it
    // when there are fewer NICs than accelerators. An accelerator takes the function of each
    // of its NICs that it reaches fastest.
    std::vector<bool> paired(nics.size(), false);
    for (const auto &[nearest, accels] : accel_by_nearest) {
        const bool share = nearest.size() < accels.size();
        if (share) {
            NIXL_DEBUG << "Fewer NICs (" << nearest.size() << ") than accelerators ("
                       << accels.size() << ") nearest to them - sharing all NICs with each "
                       << "accelerator";
        }
        const size_t per_accel = nearest.size() / accels.size();
        const size_t extra = nearest.size() % accels.size();
        size_t next = 0;
        for (size_t i = 0; i < accels.size(); ++i) {
            NicGroup group{};
            group.has_accel = true;
            group.closest_accel = discovered_accel[accels[i]];
            const size_t first = share ? 0 : next;
            const size_t count = share ? nearest.size() : per_accel + (i < extra ? 1 : 0);
            for (size_t k = first; k < first + count; ++k) {
                const std::vector<size_t> &members = functions[nearest[k]];
                size_t function = members.front();
                if (members.size() > 1) {
                    std::vector<const NicInfo *> candidates;
                    for (size_t member : members) {
                        candidates.push_back(&nics[member]);
                    }
                    function = static_cast<size_t>(
                        fastestFunction(group.closest_accel.hwloc_node, candidates) - nics.data());
                }
                group.nics.push_back(nics[function]);
                paired[function] = true;
            }
            next = first + count;
            nic_groups.push_back(group);
        }
    }

    // A NIC function no accelerator takes stays in a group of its own
    for (size_t nic_idx = 0; nic_idx < nics.size(); ++nic_idx) {
        if (!paired[nic_idx]) {
            NicGroup group{};
            group.nics.push_back(nics[nic_idx]);
            group.has_accel = false;
            nic_groups.push_back(group);
        }
    }

    NIXL_TRACE << "NIXL topology grouping created " << nic_groups.size() << " NIC groups";

    // Log the groups for debugging
    for (size_t i = 0; i < nic_groups.size(); ++i) {
        const auto &group = nic_groups[i];
        if (group.has_accel) {
            NIXL_TRACE << "Group " << i << ": Accelerator " << std::hex
                       << group.closest_accel.domain_id << ":"
                       << static_cast<int>(group.closest_accel.bus_id) << ":"
                       << static_cast<int>(group.closest_accel.device_id) << "."
                       << static_cast<int>(group.closest_accel.function_id) << std::dec << " → "
                       << group.nics.size() << " NICs";
        } else {
            NIXL_TRACE << "Group " << i << ": No accelerator → " << group.nics.size() << " NICs";
        }
    }
    return NIXL_SUCCESS;
}
