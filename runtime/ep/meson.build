# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

if not cuda_dep.found()
    error('CUDA not found for requested NIXL EP runtime build')
endif

nvcc = meson.get_compiler('cuda')
if nvcc.version().version_compare('<13.0')
    warning('NIXL EP runtime requires CUDA 13.0 or newer, skipping the runtime build')
    subdir_done()
endif

if not ucx_dep.found()
    error('UCX not found for requested NIXL EP runtime build')
endif

if not ucx_gpu_device_api_available
    error('UCX GPU device API is unavailable for requested NIXL EP runtime build')
endif

torch_check = run_command(py, '-c', 'import torch', check: false)
if torch_check.returncode() != 0
    error('PyTorch not found for requested NIXL EP runtime build')
endif

if absl_strings_dep.type_name() == 'internal'
    absl_str_format_dep = absl_strings_dep
else
    absl_str_format_dep = dependency('absl_str_format',
        version: '==' + absl_strings_dep.version(), allow_fallback: false)
endif

v2_cuda_include_root = cuda_inc_path
if v2_cuda_include_root == ''
    # Query the selected compiler's toolkit, including any configured wrapper.
    v2_cuda_config = run_command(nvcc.cmd_array(), '-v', '__nixl_determine_cuda', check: false)
    foreach line : (v2_cuda_config.stdout() + v2_cuda_config.stderr()).split('\n')
        if line.startswith('#$ TOP=')
            v2_cuda_include_root = join_paths(line.substring(7).strip(), 'include')
        endif
    endforeach
    if v2_cuda_include_root == ''
        error('Cannot locate the selected CUDA compiler toolkit: set cudapath_inc to its include directory')
    endif
else
    v2_cuda_include_root = join_paths(meson.project_source_root(), v2_cuda_include_root)
endif
v2_cccl_include_root = join_paths(v2_cuda_include_root, 'cccl')
if not fs.is_file(join_paths(v2_cccl_include_root, 'cuda', 'atomic'))
    error('CUDA CCCL header cuda/atomic not found under ' + v2_cccl_include_root +
          ': set cudapath_inc to the selected CUDA 13 toolkit include directory')
endif

have_v2_ucx_device_api = nvcc.compiles('''
        #include <ucp/api/device/ucp_device_impl.h>
        #if !defined(UCT_CUDA_IPC_SUPPORTED) || !UCT_CUDA_IPC_SUPPORTED
        #error "UCX CUDA IPC support is required"
        #endif
        int main() { return 0; }
    ''',
    dependencies: [ucx_dep, cuda_dep],
    args: nvcc_flags + ['-I' + v2_cccl_include_root],
    name: 'NIXL EP runtime UCX device API with CUDA IPC')
if not have_v2_ucx_device_api
    error('UCX device API with CUDA IPC is unavailable for requested NIXL EP runtime build')
endif

if ucx_path != ''
    v2_ucx_include_root = join_paths(meson.project_source_root(), ucx_inc_path)
else
    v2_ucx_include_root = ucx_dep.get_variable(pkgconfig: 'includedir', default_value: '')
endif
if v2_ucx_include_root == '' or not fs.is_dir(v2_ucx_include_root)
    error('Cannot locate the include directory for the linked UCX for requested NIXL EP runtime build')
endif

torch_dir = run_command(
    py, '-c', 'import os, torch; print(os.path.dirname(torch.__file__))',
    check: true,
).stdout().strip()
torch_include_base = join_paths(torch_dir, 'include')
torch_lib_dir = join_paths(torch_dir, 'lib')
torch_inc_dirs = [
    include_directories(torch_include_base),
    include_directories(join_paths(torch_include_base, 'torch')),
    include_directories(join_paths(torch_include_base, 'torch', 'csrc', 'api', 'include')),
    include_directories(join_paths(torch_include_base, 'ATen')),
]
torch_dep = declare_dependency(
    include_directories: torch_inc_dirs,
    link_args: ['-L' + torch_lib_dir, '-ltorch', '-ltorch_python', '-ltorch_cuda'],
)

nixl_lib_dir = join_paths(meson.project_build_root(), 'src', 'core')

v2_inc_dirs = [
    nixl_inc_dirs,
    nixl_device_api_inc_dirs,
    include_directories('csrc'),
    include_directories('python/include'),
    torch_inc_dirs,
]

torch_ver = run_command(
    py, '-c', 'import torch; print("".join(torch.__version__.split(".")[:2]))',
    check: true,
).stdout().strip()
v2_ext_name = 'nixl_ep_v2_cpp_torch' + torch_ver

v2_cpp_args = [
    '-I' + v2_cccl_include_root,
    '-DTORCH_EXTENSION_NAME=' + v2_ext_name,
    '-Wno-deprecated-declarations',
    '-Wno-unused-variable',
    '-Wno-sign-compare',
    '-Wno-reorder',
    '-Wno-attributes',
    '-Wno-unknown-pragmas',
    '-Wno-unused-function',
]
v2_cuda_args = [
    '-I' + v2_cccl_include_root,
    '-DTORCH_EXTENSION_NAME=' + v2_ext_name,
    '--extended-lambda',
    '--expt-relaxed-constexpr',
    '--diag-suppress=128,2417',
    '-Xcompiler', '-Wno-deprecated-declarations',
    '-Xcompiler', '-Wno-unused-variable',
    '-Xcompiler', '-Wno-sign-compare',
    '-Xcompiler', '-Wno-reorder',
    '-Xcompiler', '-Wno-attributes',
    '-Xcompiler', '-Wno-unknown-pragmas',
    '-Xcompiler', '-Wno-unused-function',
]

v2_topk_idx_bits = run_command(py, '-c',
    'import os; print(os.getenv("NIXL_EP_NUM_TOPK_IDX_BITS", "64"))', check: true).stdout().strip()
if v2_topk_idx_bits not in ['32', '64']
    error('NIXL_EP_NUM_TOPK_IDX_BITS must be 32 or 64 when building the NIXL EP runtime')
endif
v2_cpp_args += ['-DEP_NUM_TOPK_IDX_BITS=' + v2_topk_idx_bits]
v2_cuda_args += ['-DEP_NUM_TOPK_IDX_BITS=' + v2_topk_idx_bits]

v2_override_options = []
if get_option('buildtype') == 'debug'
    v2_override_options = ['buildtype=release', 'optimization=3', 'debug=false']
    v2_cpp_args += ['-g']
endif

v2_build_rpath = torch_lib_dir
v2_build_rpath += ':' + nixl_lib_dir
v2_install_rpath = join_paths(get_option('prefix'), get_option('libdir'))
v2_install_rpath += ':' + join_paths(get_option('prefix'), get_option('libdir'), 'plugins')
v2_install_rpath += ':' + torch_lib_dir
v2_install_dir = join_paths(cuda_wheel_dir, 'runtime', 'ep')

py.extension_module(
    v2_ext_name,
    [
        'csrc/python_api.cpp',
        'csrc/elastic/buffer_base.cpp',
        'csrc/elastic/elastic_buffer.cpp',
        'csrc/elastic/afd_buffer.cpp',
        'csrc/kernels/backend/nixl.cpp',
        'csrc/kernels/backend/nixl_device.cu',
    ],
    subdir: v2_install_dir,
    dependencies: [nixl_dep, nixl_common_dep, pybind_dep, cuda_dep, torch_dep, ucx_dep, absl_str_format_dep],
    include_directories: v2_inc_dirs,
    cpp_args: v2_cpp_args,
    cuda_args: v2_cuda_args,
    link_with: [nixl_lib],
    build_rpath: v2_build_rpath,
    install_rpath: v2_install_rpath,
    override_options: v2_override_options,
    install: true,
)

# Compile every JIT kernel include against the same transport headers during
# the normal build, without installing or running the probe.
executable(
    'nixl_ep_v2_indexing_probe',
    'csrc/indexing/main.cu',
    dependencies: [cuda_dep, ucx_dep],
    include_directories: v2_inc_dirs,
    cuda_args: v2_cuda_args + ['-DEP_NIXL_DEVICE_API=1'],
    override_options: v2_override_options,
    build_by_default: true,
    install: false,
)

py.install_sources(
    'python/__init__.py',
    subdir: v2_install_dir,
    pure: false,
)
py.install_sources(
    'python/buffers/__init__.py',
    'python/buffers/_base.py',
    'python/buffers/afd.py',
    'python/buffers/elastic.py',
    'python/buffers/handle.py',
    subdir: join_paths(v2_install_dir, 'buffers'),
    pure: false,
)
py.install_sources(
    'python/utils/__init__.py',
    'python/utils/envs.py',
    'python/utils/event.py',
    'python/utils/math.py',
    'python/utils/nixl_bootstrap.py',
    'python/utils/nixl_fabric.py',
    'python/utils/nixl_topology.py',
    'python/utils/profiling.py',
    'python/utils/refs.py',
    'python/utils/semantic.py',
    'python/utils/testing.py',
    subdir: join_paths(v2_install_dir, 'utils'),
    pure: false,
)

v2_include_install_dir = join_paths(py.get_install_dir(), v2_install_dir, 'include')
install_subdir(
    'python/include/nixl_ep_v2',
    install_dir: v2_include_install_dir,
)
install_subdir(
    join_paths(meson.project_source_root(), 'src', 'api', 'device', 'gpu'),
    install_dir: v2_include_install_dir,
    exclude_files: ['meson.build'],
)
install_data(
    join_paths(meson.project_source_root(), 'src', 'api', 'cpp', 'nixl_types.h'),
    install_dir: v2_include_install_dir,
)
install_data(
    join_paths(meson.project_source_root(), 'src', 'utils', 'device', 'proxy', 'proxy_protocol.h'),
    install_dir: join_paths(v2_include_install_dir, 'device', 'proxy'),
)
foreach ucx_header_dir : ['ucp', 'uct', 'ucs']
    install_subdir(
        join_paths(v2_ucx_include_root, ucx_header_dir),
        install_dir: v2_include_install_dir,
    )
endforeach
