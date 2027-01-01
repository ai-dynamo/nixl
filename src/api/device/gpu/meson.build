# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

if get_option('install_headers')
    install_headers(
        'nixl_device.cuh',
        'device_types.cuh',
        install_dir: prefix_inc + '/gpu',
    )
    install_headers(
        'impl/device_dispatch.cuh',
        'impl/level_utils.cuh',
        install_dir: prefix_inc + '/gpu/impl',
    )
    install_headers('impl/ucx/device_ucx.cuh', install_dir: prefix_inc + '/gpu/impl/ucx')
    install_headers(
        'impl/gpunetio/device_gpunetio.cuh',
        'impl/gpunetio/device_gpunetio_batch.cuh',
        'impl/gpunetio/device_gpunetio_compat.cuh',
        'impl/gpunetio/device_gpunetio_scalar_batch.cuh',
        'impl/gpunetio/device_gpunetio_types.h',
        install_dir: prefix_inc + '/gpu/impl/gpunetio',
    )
    install_headers(
        'impl/proxy/device_proxy.cuh',
        'impl/proxy/device_proxy_ring.cuh',
        install_dir: prefix_inc + '/gpu/impl/proxy',
    )
endif
