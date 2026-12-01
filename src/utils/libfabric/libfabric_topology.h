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
#ifndef NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_TOPOLOGY_H
#define NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_TOPOLOGY_H

#include "libfabric_common.h"
#include "nixl.h"
#include <hwloc.h>
#include <unordered_map>

/**
 * @brief Topology discovery and management for AWS instances with EFA devices
 *
 * Automatically discovers system topology using hwloc and maps accelerators to EFA devices
 * based on PCIe proximity for optimal performance. Falls back to TCP/sockets
 * when EFA devices are not available.
 */
class nixlLibfabricTopology {
private:
    // PCI bus ID to EFA device mapping: "0000:72:00.0"→[efa0,efa1], etc.
    std::unordered_map<std::string, std::vector<std::string>> pci_to_efa_devices;

    // All available network devices discovered on this system
    std::vector<std::string> all_devices;

    // Network fabric name (efa-direct, efa, tcp, sockets, etc.)
    std::string provider_name;

    // System information
    int num_aws_accel; // AWS Trainium accelerators
    int num_nvidia_accel; // NVIDIA GPU accelerators
    int num_amd_accel; // AMD GPU accelerators
    int num_numa_nodes;
    int num_devices;

    // Discovery state
    bool topology_discovered;

    // hwloc topology handle
    hwloc_topology_t hwloc_topology;

    // PCIe to Libfabric device mapping
    std::unordered_map<std::string, std::string> pcie_to_libfabric_map;
    std::unordered_map<std::string, std::string> libfabric_to_pcie_map;

    // bandwidth of each NIC
    std::unordered_map<std::string, size_t> nic_speed_map;

    // bandwidth of each NUMA node (i.e. capacity limited by PCIe switch)
    std::vector<size_t> numa_speed_map;
    size_t avg_numa_speed; // average (per NUMA node) PCIe capacity

    // Helper methods
    nixl_status_t
    discoverProviderWithDevices();
    nixl_status_t
    discoverTopology();

    // hwloc-based discovery methods
    nixl_status_t
    initHwlocTopology();
    nixl_status_t
    discoverHwlocTopology();
    nixl_status_t
    buildPcieToLibfabricMapping();
    nixl_status_t
    discoverAccelWithHwloc();
    nixl_status_t
    discoverRDMADevicesWithHwloc();
    nixl_status_t
    buildAccelToEfaMapping();
    void
    buildNicInfoMap();
    void
    cleanupHwlocTopology();

    // Neuron/EFA preflight helpers -- log an actionable NIXL_INFO/NIXL_WARN at plugin
    // init time when the discovered Neuron accelerator count doesn't match the EFA NIC
    // count. Called from discoverTopology() after accelerator + NIC discovery are done.
    // See ai-dynamo/nixl#1994 for background.
    void
    neuronEfaPreflightForEfaProvider();
    void
    neuronEfaPreflightForNonEfaProvider();

    // Data structures for NIXL topology-aware grouping algorithm
    struct NicInfo {
        std::string libfabric_name;
        hwloc_obj_t hwloc_node;
        size_t line_speed; // Gbps (decimal, as multiple of 10^9, not 2^30)
        size_t upstream_link_speed; // Gbps (decimal, as multiple of 10^9, not 2^30)
        uint16_t numa_node_id;
        uint16_t domain_id;
        uint8_t bus_id;
        uint8_t device_id;
        uint8_t function_id;
        uint16_t parent_switch_domain;
        uint8_t parent_switch_bus_id;
        size_t parent_switch_link_speed; // Gbps (decimal, as multiple of 10^9, not 2^30)
        // True when this NIC meets every accelerator paired with it below a PCIe switch.
        // buildTopologyAwareGrouping() sets it.
        bool accel_via_pcie_switch;
        // False when another NIC on the same NUMA node is nearer to its memory by pathDistance(),
        // or when another function of the same NIC reaches that memory faster.
        // markNumaNearestNics() sets it.
        bool numa_nearest;
        // Name of the first EFA device, in PCIe bus order, of the NIC this device is a PCI
        // function of; its own name when the NIC has no other function. groupPhysicalNics()
        // sets it.
        std::string physical_nic;
    };

    struct AccelInfo {
        hwloc_obj_t hwloc_node;
        uint16_t domain_id;
        uint8_t bus_id;
        uint8_t device_id;
        uint8_t function_id;
    };

    struct NicGroup {
        std::vector<NicInfo> nics;
        AccelInfo closest_accel;
        bool has_accel;
    };

    // NIC info map (required for NUMA-aware rail selection)
    typedef std::unordered_map<std::string, NicInfo> NicInfoMap;
    NicInfoMap nic_info_map;
    size_t avg_nic_speed; // average NIC speed
    size_t avg_nic_upstream_speed; // average NIC upstream link speed
    bool has_pcie_devices_;

    // Kind of EFA device the "nics" setting keeps: "rdma" (the default) or "converged"
    std::string nics_;
    // True when the setting was given, even as an empty value
    bool nics_set_;

    // NIXL topology-aware grouping algorithm methods
    nixl_status_t
    buildTopologyAwareGrouping();
    nixl_status_t
    buildFallbackMapping();
    nixl_status_t
    groupNicsWithAccel(const std::vector<NicInfo> &discovered_nics,
                       const std::vector<AccelInfo> &discovered_accel,
                       std::vector<NicGroup> &nic_groups);

    // Sets NicInfo::physical_nic. Two EFA devices are PCI functions of one NIC when their
    // NodeGUIDs agree in the low 32 bits except bit 0, and no other EFA device shares that key.
    void
    groupPhysicalNics();

    // Of the PCI functions of one NIC, the one the path from source reaches fastest by
    // pathBottleneck(), then nearest by pathDistance(), then first in PCIe bus order.
    static const NicInfo *
    fastestFunction(hwloc_obj_t source, const std::vector<const NicInfo *> &functions);

    // Leaves out the EFA devices of the kind the "nics" setting does not keep, rdma by default.
    // RDMA devices are local to an accelerator, the ones accelerator grouping maps to it, and
    // converged devices are local to none of the accelerators; converged keeps the RDMA devices
    // when there is no converged device. Every function of a NIC is of the kind of the NIC,
    // which is RDMA when grouping maps any of them to an accelerator.
    void
    selectNics();

    // Clears NicInfo::numa_nearest of the NICs farther from their NUMA node than another, and
    // of every function of a nearest NIC but the one that reaches the node fastest.
    void
    markNumaNearestNics();

    // Moves the devices that no accelerator or NUMA node selects to the end of all_devices,
    // so that rail 0, which carries notifications and handshakes, carries data as well.
    void
    orderUnusedDevicesLast();

    // hwloc helper methods
    std::string
    getPcieAddressFromHwlocPcidev(const hwloc_obj_attr_u::hwloc_pcidev_attr_s &pcidev) const;
    std::string
    getPcieAddressFromHwlocObj(hwloc_obj_t obj) const;
    bool
    isNvidiaAccel(hwloc_obj_t obj) const;
    bool
    isNeuronAccel(hwloc_obj_t obj) const;
    bool
    isAmdAccel(hwloc_obj_t obj) const;

    // retrieves line speed of NIC from map
    size_t
    getPcieDevSpeed(const std::string &pcie_addr);

    // finds out the NUMA node id of a PCIe device
    // returns INVALID_NUMA_NODE_ID if not found or error occurred
    uint16_t
    getPcieDevNumaNodeId(hwloc_obj_t obj, const std::string &pcie_addr);

    // finds out the PCIe domain, bus id and link speed of the topmost parent switch of this device
    bool
    getPcieDevParentSwitchData(hwloc_obj_t obj,
                               const std::string &pcie_addr,
                               uint16_t &domain,
                               uint8_t &bus_id,
                               size_t &link_speed);

    void
    collectNicInfo(NicInfo &nic,
                   const std::string &name,
                   const std::string &pcie_addr,
                   hwloc_obj_t hwloc_node,
                   uint16_t domain_id,
                   uint8_t bus_id,
                   uint8_t device_id,
                   uint8_t function_id);

    // finds out the PCIe bandwidth limit of all NUMA nodes (determined by sum of connected PCIe
    // switches/bridges)
    void
    buildNumaSpeedMap();

    // calculates once the average bandwidth limit per NUMA node
    void
    calcAvgNumaNodeBandwidth();

    // calculates once the average NIC line speed
    void
    calcAvgNicBandwidth();

    // calculates once the average NIC upstream link speed
    void
    calcAvgNicUpstreamBandwidth();

public:
    // Automatically discovers topology. custom_params may carry "nics" (see selectNics()).
    explicit nixlLibfabricTopology(const nixl_b_params_t &custom_params = nixl_b_params_t());
    ~nixlLibfabricTopology();

    // Accelerator-based queries (main interface)
    std::vector<std::string>
    getEfaDevicesForPci(const std::string &pci_bus_id) const;

    // True when obj is a PCIe switch, that is a bridge whose upstream side is PCI.
    // Applied to the common ancestor of two devices, it reports whether a PCIe path runs
    // between them.
    static bool
    isPcieSwitch(hwloc_obj_t obj);

    /**
     * @brief Distance between two topology objects: the PCIe bridges on the path between them,
     * plus every Package, Group or Die it crosses, not counting the object where the two paths
     * meet.
     * @param from The first object.
     * @param to The second object.
     * @param[out] meeting When not null, set to the object where the two paths meet.
     * @return The distance, or -1 when either object is null or they share no ancestor.
     */
    static int
    pathDistance(hwloc_obj_t from, hwloc_obj_t to, hwloc_obj_t *meeting = nullptr);

    /**
     * @brief Slowest PCIe link on the path between two topology objects: the link speed of
     * every PCI device and of every bridge with a PCI upstream side on the path, the two
     * objects included and the object where the two paths meet left out. A speed of zero is
     * unknown and skipped.
     * @param from The first object.
     * @param to The second object.
     * @return The speed in GB/s, or 0 when no speed on the path is known, either object is
     * null or they share no ancestor.
     */
    static float
    pathBottleneck(hwloc_obj_t from, hwloc_obj_t to);

    // True when this EFA device and the accelerator paired with it sit under a common
    // PCIe switch, so the device reaches GPU memory over PCIe.
    //
    // A caller exporting a CUDA dmabuf combines this with the registration's
    // iface == FI_HMEM_CUDA: it requests the GPU's PCIe aperture (BAR1) mapping when both
    // hold, and the platform default mapping otherwise. The two mappings differ on a
    // platform where GPU memory carries several address windows, such as GB200, where HBM
    // is also mapped into the Grace CPU's coherent space and a device reaching HBM through
    // the CPU addresses it through that window.
    //
    // Grouping pairs NICs with NVIDIA and AMD accelerators, so an AMD/ROCr host answers
    // true here as well, and every device on a Trainium host answers false. An unknown
    // device, a device grouping leaves unpaired, and a host where grouping stays idle all
    // answer false.
    bool
    nicSharesPcieSwitchWithAccel(const std::string &efa_device) const;

    // System information
    int
    getNumAwsAccel() const {
        return num_aws_accel;
    }

    int
    getNumNvidiaAccel() const {
        return num_nvidia_accel;
    }

    int
    getNumAmdAccel() const {
        return num_amd_accel;
    }

    const std::vector<std::string> &
    getAllDevices() const {
        return all_devices;
    }

    std::string
    getProviderName() const {
        return provider_name.empty() ? "libfabric" : provider_name;
    }

    // Validation
    bool
    isTopologyDiscovered() const {
        return topology_discovered;
    }

    bool
    isValidDevice(const std::string &efa_device) const;

    enum fi_hmem_iface
    getMrAttrIface(int device_id) const {
        if (device_id < num_nvidia_accel) {
            return FI_HMEM_CUDA;
        } else if (device_id < num_nvidia_accel + num_amd_accel) {
            return FI_HMEM_ROCR;
        } else {
            return FI_HMEM_NEURON;
        }
    }

    /** @brief Invalid NUMA node id constant. */
    static const uint16_t INVALID_NUMA_NODE_ID = UINT16_MAX;

    /** @brief Queries whether there is any NIC with PCIe bus info. */
    inline bool
    hasPcieDevices() const {
        return has_pcie_devices_;
    }

    /**
     * @brief Retrieves the NUMA node id with which the given EFA device is associated.
     * @param efa_device The EFA device for which its associated NUMA node is to be retrieved.
     * @return The NUMA node id or @ref INVALID_NUMA_NODE_ID if failed.
     */
    uint16_t
    getDeviceNumaNode(const std::string &efa_device) const;

    /**
     * @brief Retrieves topology info of an EFA device.
     * @param efa_device The EFA device name.
     * @param[out] numa_node_id The NUMA node id of the EFA device.
     * @param[out] device_link_speed The upstream link speed of the EFA device.
     * @param[out] parent_switch_domain The PCIe domain of the topmost parent PCIe switch/bridge of
     * the EFA device.
     * @param[out] parent_switch_bus_id The PCIe bus id of the topmost parent PCIe switch/bridge of
     * the EFA device.
     * @param[out] parent_switch_link_speed The link speed (in Gbps) of the parent PCI
     * switch/bridge.
     * @return True if succeeded, otherwise (EFA device not found) false.
     */
    bool
    getPcieDevData(const std::string &efa_device,
                   uint16_t &numa_node_id,
                   size_t &device_link_speed,
                   uint16_t &parent_switch_domain,
                   uint8_t &parent_switch_bus_id,
                   size_t &parent_switch_link_speed) const;

    /**
     * @brief Queries whether an EFA device is among the devices nearest to its NUMA node's
     * memory by pathDistance(). Only those carry NUMA-aware DRAM_SEG rails. An unknown device, or
     * one not associated with a NUMA node, answers true.
     */
    bool
    isNumaNearestDevice(const std::string &efa_device) const;

    /**
     * @brief Retrieves the average bandwidth limit per NUMA node. This bandwidth limit of a single
     * NUMA node is the sum of the link speed of all topmost PCIe switches connected to the parent
     * package of the NUMA node, that have at least one subordinate EFA device.
     * @return The average bandwidth limit per NUMA node.
     */
    inline size_t
    getAvgNumaNodeBandwidth() const {
        return avg_numa_speed;
    }

    /**
     * @brief Retrieves the average NIC bandwidth in Gbps (decimal, as multiple of 10^9, not 2^30).
     * This is the speed as reported by fi_getinfo().
     */
    inline size_t
    getAvgNicBandwidth() const {
        return avg_nic_speed;
    }

    /**
     * @brief Retrieves the average NIC upstream link bandwidth in Gbps (decimal, as multiple of
     * 10^9, not 2^30). This is the link speed of the PCIe device as reported by hwloc.
     */
    inline size_t
    getAvgNicUpstreamBandwidth() const {
        return avg_nic_upstream_speed;
    }

    /**
     * @brief Retrieves the total number of NICs, as correlated from hwloc. This differs from
     * all_devices array which gathers info from fi_getinfo.
     */
    inline size_t
    getTotalNicCount() const {
        return nic_info_map.size();
    }

    /**
     * @brief Retrieves the average number of rails per NUMA node.
     */
    size_t
    getNumaRailCount() const;

    // Debug/info
    void
    printTopologyInfo() const;
    std::string
    getTopologyString() const;
};

#endif // NIXL_SRC_UTILS_LIBFABRIC_LIBFABRIC_TOPOLOGY_H
