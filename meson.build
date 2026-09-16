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

project('nixl', 'CPP', 'C', version: '1.6.0',
    default_options: ['buildtype=release',
                'werror=true',
                'cpp_std=c++20',
                'prefix=/opt/nvidia/nvda_nixl'],
    meson_version: '>= 0.64.0'
)

enable_plugins_opt = get_option('enable_plugins')
disable_plugins_opt = get_option('disable_plugins')
is_explicit_enable = enable_plugins_opt != ''

if enable_plugins_opt != '' and disable_plugins_opt != ''
    error('Cannot specify both enable_plugins and disable_plugins options')
endif

all_plugins = ['UCX', 'LIBFABRIC', 'POSIX', 'OBJ', 'REDIS', 'WQS', 'DAOS', 'GDS', 'GDS_MT', 'AIS', 'MOONCAKE', 'HF3FS', 'GUSLI', 'SPDK', 'GPUNETIO', 'UCCL', 'AZURE_BLOB', 'INFINIA', 'TELEMETRY_DOCA', 'DOCA_MEMOS', 'NVCOMP']

enabled_plugins = {}

if enable_plugins_opt != ''
    enabled_plugins_list = []
    foreach p : enable_plugins_opt.split(',')
        p_stripped = p.strip()
        if p_stripped not in all_plugins
            error('Requested plugin "' + p_stripped + '" is not available. Available plugins are: ' + ', '.join(all_plugins))
        endif
        enabled_plugins_list += [p_stripped]
    endforeach

    foreach plugin : all_plugins
        enabled_plugins += {plugin: plugin in enabled_plugins_list}
    endforeach

    message('Building only selected plugins: ' + enable_plugins_opt)
elif disable_plugins_opt != ''
    disabled_plugins_list = []
    foreach p : disable_plugins_opt.split(',')
        p_stripped = p.strip()
        if p_stripped not in all_plugins
            error('Cannot exclude unknown plugin "' + p_stripped + '". Available plugins are: ' + ', '.join(all_plugins))
        endif
        disabled_plugins_list += [p_stripped]
    endforeach

    foreach plugin : all_plugins
        enabled_plugins += {plugin: plugin not in disabled_plugins_list}
    endforeach

    message('Building all plugins except: ' + disable_plugins_opt)
else
    foreach plugin : all_plugins
        enabled_plugins += {plugin: true}
    endforeach

    message('Building all available plugins')
endif

# set up some global vars for compiler, platform, configuration, etc.
cpp = meson.get_compiler('cpp')
fs = import('fs')

dl_dep = cpp.find_library('dl', required: true)
rt_dep = cpp.find_library('rt', required: true)
thread_dep = dependency('threads')

# Forced to ignore this error due to:
# https://github.com/abseil/abseil-cpp/issues/1779
# This must be global since subprojects cannot be assigned with arguments.
# Adding this configuration only for release build to consider it while developing.
# NOTE: Must be declared before any subproject fallback that builds a target
# (e.g. liburing wrap), because Meson forbids add_global_arguments after targets.
if get_option('buildtype') == 'release'
  abseil_flags = cpp.get_supported_arguments('-Wno-error=maybe-uninitialized', '-Wno-maybe-uninitialized')
  add_global_arguments(abseil_flags, language: 'cpp')
endif

# Configure NDEBUG for release builds. Used by Abseil to strip DCHECK assertions,
# DVLOG and the Mutex deadlock detector at compile time. Global so that the
# Abseil subproject fallback is built with the same setting as NIXL itself.
if get_option('buildtype') == 'release'
  add_global_arguments('-DNDEBUG', language: 'cpp')
endif

# Sanitizer build, selected with -Dsanitizer=. Maps to -fsanitize and folds in
# the third-party build workarounds so a plain `-Dsanitizer=...` build compiles:
#  - undefined: GCC's UBSan null checks break Abseil's constexpr function-pointer
#    comparison (GCC #71962, abseil-cpp#1634); drop those sub-checks. ASan still
#    catches real null dereferences at runtime.
#  - thread: GCC cannot instrument std::atomic_thread_fence in the Taskflow
#    headers and -Werror turns the -Wtsan warning fatal; downgrade it.
sanitizer = get_option('sanitizer')
if sanitizer != 'none'
  sanitizer_flag = '-fsanitize=' + sanitizer
  add_project_arguments(sanitizer_flag, language: 'cpp')
  add_project_link_arguments(sanitizer_flag, language: 'cpp')
  sanitizer_parts = sanitizer.split(',')
  if sanitizer_parts.contains('address')
    add_project_arguments('-fno-omit-frame-pointer', language: 'cpp')
  endif
  if sanitizer_parts.contains('undefined')
    add_project_arguments(cpp.get_supported_arguments('-fno-sanitize=null,nonnull-attribute,returns-nonnull-attribute'), language: 'cpp')
  endif
  if sanitizer_parts.contains('thread')
    add_project_arguments(cpp.get_supported_arguments('-Wno-error=tsan'), language: 'cpp')
  endif
endif

# Check for libaio (for LINUX AIO plugin and test)
has_linux_aio = false
linux_aio_dep = cpp.find_library('aio', required: false)
if linux_aio_dep.found()
    has_linux_aio = cpp.has_function('io_setup', prefix: '#include <libaio.h>',  dependencies: [linux_aio_dep])
endif

# Check for liburing
has_io_uring = false
io_uring_dep = dependency('liburing', required: false,
                          fallback: ['liburing'],
                          default_options: ['default_library=shared'])
if io_uring_dep.found()
  if io_uring_dep.type_name() == 'internal'
    # Internal (subproject) deps cannot be passed to compiler checks in meson
    # < 1.5.  Retrieve the include dirs from the already-configured subproject
    # and probe the header directly.
    liburing_subproj = subproject('liburing')
    has_io_uring = cpp.has_header_symbol('liburing.h', 'io_uring_queue_init_params',
                                         include_directories: liburing_subproj.get_variable('inc'))
  else
    has_io_uring = cpp.has_function('io_uring_queue_init_params',
                                    prefix: '#include <liburing.h>',
                                    dependencies: [io_uring_dep])
  endif
endif

# Check for POSIX aio
has_posix_aio = cpp.has_function('aio_cancel', prefix: '#include <aio.h>', dependencies: [rt_dep])

# Check whether the POSIX plugin is enabled
has_posix_plugin = has_linux_aio or has_io_uring or has_posix_aio

# Check for CUObject Client library. The pkg-config module is versioned as
# cuobjclient-<major>.<minor>, so ask pkg-config what the build environment
# actually provides rather than relying only on a hardcoded list, which goes
# stale with every CUDA release. The static list below is the fallback for
# environments where pkg-config cannot be invoked directly.
cuobj_dep = dependency('', required: false)
_cuobj_modules = []
_cuobj_probe = run_command('sh', '-c',
    'pkg-config --list-all 2>/dev/null | cut -d" " -f1 | grep "^cuobjclient-" | sort -V -r',
    check: false)
if _cuobj_probe.returncode() == 0
    foreach _line : _cuobj_probe.stdout().strip().split('\n')
        if _line != ''
            _cuobj_modules += _line
        endif
    endforeach
endif
foreach _fallback : ['cuobjclient-13.4', 'cuobjclient-13.3', 'cuobjclient-13.2', 'cuobjclient-13.1']
    if _fallback not in _cuobj_modules
        _cuobj_modules += _fallback
    endif
endforeach
foreach _cuobj_pkg : _cuobj_modules
    _candidate = dependency(_cuobj_pkg, required: false)
    if _candidate.found()
        cuobj_dep = _candidate
        message('Found CUObjClient pkg-config module: ' + _cuobj_pkg)
        break
    endif
endforeach
if cuobj_dep.found()
    add_project_arguments('-DHAVE_CUOBJ_CLIENT', language: ['cpp'])
    summary({'cuObject (OBJ plugin RDMA)': 'enabled'}, section: 'Dependencies')
else
    warning('cuObjClient not found: the OBJ plugin will be built WITHOUT cuObject ' +
            'RDMA acceleration. Searched pkg-config modules: ' +
            ', '.join(_cuobj_modules) + '. Install the libcuobjclient development ' +
            'package, which provides cuobjclient-<version>.pc, and make sure ' +
            'pkg-config can find it (PKG_CONFIG_PATH).')
    summary({'cuObject (OBJ plugin RDMA)': 'DISABLED - cuobjclient not found'},
            section: 'Dependencies')
endif

taskflow_proj = dependency('taskflow', fallback: ['taskflow', 'taskflow_dep'])

cuda_inc_path = get_option('cudapath_inc')
cuda_lib_path = get_option('cudapath_lib')
cuda_stub_path = get_option('cudapath_stub')

if cuda_lib_path == ''
    cuda_dep = dependency('cuda', required : false, modules : [ 'cudart', 'cuda' ])
    if not cuda_dep.found()
        # Meson is not detecting CUDA reliably on ARM, fallback to default
        cuda_home = run_command('bash', '-c', 'echo $CUDA_HOME').stdout().strip()
        if cuda_home == ''
            cuda_home = '/usr/local/cuda'
        endif
        cuda_lib = cuda_home + '/lib64'
        cuda_inc = cuda_home + '/include'
        cuda_stub = cuda_lib + '/stubs'
        if fs.exists(cuda_lib) and fs.exists(cuda_inc)
            cuda_dep = declare_dependency(
              link_args : ['-L' + cuda_lib, '-L' + cuda_stub, '-lcuda', '-lcudart'],
              include_directories : include_directories(cuda_inc))
            if cuda_dep.found()
                message('Found CUDA installation through fallback method:', cuda_home)
            endif
        endif
    endif
else
    message('cuda lib path ', cuda_lib_path)
    if cuda_stub_path == ''
        cuda_stub_path = cuda_lib_path + '/stubs'
    endif
    cuda_dep = declare_dependency(
    link_args : ['-L' + cuda_lib_path, '-L' + cuda_stub_path, '-lcuda', '-lcudart'],
    include_directories : include_directories(cuda_inc_path))
endif

if cuda_dep.found()
    add_languages('CUDA')
    cuda = import('unstable-cuda')
    nvcc = meson.get_compiler('cuda')

    cuda_arch_list = get_option('nixl_cuda_arch_list').strip()
    if cuda_arch_list == 'auto'
        if get_option('build_nixl_ep') or get_option('build_nixl_ep_runtime')
            cuda_arch_list = '90,100,103,120'
        else
            cuda_arch_list = '80,86,89,90,100,103,120'
        endif
    endif

    nvcc_flags = []
    nvcc_flags_link = []
    nvcc_ptx_arch_num = 0
    selected_cuda_archs = []
    foreach cuda_arch : cuda_arch_list.split(',')
        cuda_arch = cuda_arch.strip()
        if cuda_arch == ''
            continue
        endif
        if cuda_arch.startswith('sm_')
            cuda_arch = cuda_arch.replace('sm_', '')
        endif

        cuda_arch_num = cuda_arch.to_int()
        if cuda_arch_num > nvcc_ptx_arch_num
            nvcc_ptx_arch_num = cuda_arch_num
        endif

        cuda_compute_arch = 'compute_' + cuda_arch
        cuda_sm_arch = 'sm_' + cuda_arch
        nvcc_flags += ['-gencode', 'arch=' + cuda_compute_arch + ',code=' + cuda_sm_arch]
        nvcc_flags_link += ['-gencode=arch=' + cuda_compute_arch + ',code=' + cuda_sm_arch]
        selected_cuda_archs += [cuda_sm_arch]
    endforeach

    if selected_cuda_archs.length() == 0
        error('No CUDA targets selected')
    endif

    nvcc_ptx_arch = 'compute_' + nvcc_ptx_arch_num.to_string()
    nvcc_flags += ['-gencode', 'arch=' + nvcc_ptx_arch + ',code=' + nvcc_ptx_arch]
    nvcc_flags_link += ['-gencode=arch=' + nvcc_ptx_arch + ',code=' + nvcc_ptx_arch]

    add_project_arguments(nvcc_flags, language: 'cuda')

    # Refer to https://mesonbuild.com/Cuda-module.html
    add_project_arguments('-forward-unknown-to-host-compiler', language: 'cuda')
    add_project_arguments('-rdc=true', language: 'cuda')
    # Build all CUDA targets with C++20 to match the core's standard and ABI.
    add_project_arguments('-std=c++20', language: 'cuda')

    add_project_link_arguments(nvcc_flags_link, language: 'cuda')

    # When a sanitizer is enabled, forward its runtime to the nvcc-driven link so
    # mixed C++/CUDA executables get libasan/libubsan/libtsan directly on their
    # link line. The gtest binary is the case that bites: it compiles the
    # device_api .cu sources, so meson links it with nvcc, but the sanitizer flag
    # (added for language 'cpp' above) never reaches that link -- while its C++
    # TUs were compiled with -fsanitize. Result: "undefined reference to
    # __asan_unregister_globals ... libasan.so: DSO missing from command line".
    # nvcc's -Xcompiler treats commas as argument separators, so forward each
    # sanitizer part on its own -Xcompiler instead of -fsanitize=address,undefined.
    if sanitizer != 'none'
        foreach _san_part : sanitizer_parts
            add_project_link_arguments('-Xcompiler=-fsanitize=' + _san_part, language: 'cuda')
        endforeach
    endif
    message('nvcc version: ' + nvcc.version())
    message('CUDA targets: ' + ', '.join(selected_cuda_archs) + ' + ' + nvcc_ptx_arch)
    doca_gpunetio_dep = dependency('doca-gpunetio', version : '>=3.5', required : get_option('gpunetio_device_api').enabled())

    # Set the Python CUDA-specific wheel directory
    cuda_version_major = nvcc.version().split('.')[0]
    if cuda_version_major == '13'
        cuda_wheel_dir = 'nixl_cu13'
    else
        error('Unsupported CUDA version: ' + cuda_version_major + ' (NIXL requires CUDA 13)')
    endif
else
    warning('CUDA not found. UCX backend will be built without CUDA support, and some plugins will be disabled.')
    doca_gpunetio_dep = disabler()
    cuda_wheel_dir = 'nixl_cu13'
endif

# Allow callers (e.g. ROCm CI/Dockerfile) to override the wheel variant suffix
# without otherwise affecting the build. Non-empty value wins over the
# autodetected CUDA-major value above: e.g. -Dwheel_variant=rocm -> nixl_rocm.
wheel_variant = get_option('wheel_variant').strip()
if wheel_variant != ''
    cuda_wheel_dir = 'nixl_' + wheel_variant
endif

# AMD ROCm/HIP support for NIXL (default off).
# ROCm is requested by setting -Drocm_path=<prefix>; if rocm_path is empty,
# ROCm support is disabled. All modules/plugins/tests using ROCm should use
# the rocm_dep (and if needed, hipify_src) declared here. rocm_dep supplies
# the HIP runtime and headers, hipify_src uses hipify-perl to translate
# libfabric's CUDA sources into HIP at build time.
rocm_path = get_option('rocm_path')
if rocm_path != ''
    rocm_inc = include_directories(rocm_path + '/include')
    rocm_lib_path = rocm_path + '/lib'
    amdhip64_lib = cpp.find_library('amdhip64', dirs : [rocm_lib_path], required : true)
    if not cpp.has_header('hip/hip_runtime.h', include_directories : rocm_inc)
        error('rocm_path set but hip/hip_runtime.h not found under ' + rocm_path +
              '. Set -Drocm_path=<prefix> to the correct ROCm install root.')
    endif
    rocm_dep = declare_dependency(
        dependencies : amdhip64_lib,
        compile_args : [
            # Lets the HIP headers work under a non-hipcc host compiler.
            '-D__HIP_PLATFORM_AMD__',

            # HIP defines __noinline__, breaking toml++'s TOML_HAS_ATTR check.
            # TOML_CUDA=1 routes around that line.
            '-DTOML_CUDA=1',

            # hipify maps some CUDA driver calls to deprecated HIP APIs, and builds
            # with error=true. Drop the errors to warnings.
            '-Wno-error=deprecated-declarations',
        ],
        # find_library resolves the libraries; the rpath keeps them reachable at
        # runtime from a non-default prefix.
        link_args : ['-Wl,-rpath,' + rocm_lib_path],
        include_directories : rocm_inc,
    )
    message('ROCm/HIP enabled; toolchain path: ' + rocm_path)

    # A ROCm-only build names its Python package after the ROCm release
    # (nixl_rocm<X>_<Y>) so that wheels for different ROCm versions can coexist.
    if wheel_variant == '' and not cuda_dep.found()
        rocm_version = ''
        foreach rocm_version_file : [rocm_path / '.info' / 'version',
                                     rocm_path / 'core' / '.info' / 'version']
            if rocm_version == '' and fs.is_file(rocm_version_file)
                # Format is X.Y.Z, optionally followed by -<build>.
                rocm_version = fs.read(rocm_version_file).strip().split('-')[0]
            endif
        endforeach
        if rocm_version == '' and cpp.has_header('rocm-core/rocm_version.h', include_directories : rocm_inc)
            rocm_version = '.'.join([
                cpp.get_define('ROCM_VERSION_MAJOR',
                               prefix : '#include <rocm-core/rocm_version.h>',
                               include_directories : rocm_inc),
                cpp.get_define('ROCM_VERSION_MINOR',
                               prefix : '#include <rocm-core/rocm_version.h>',
                               include_directories : rocm_inc),
            ])
        endif
        rocm_version_parts = rocm_version.split('.')
        if rocm_version_parts.length() < 2 or rocm_version_parts[0] == '' or rocm_version_parts[1] == ''
            error('Could not determine the ROCm version under ' + rocm_path +
                  ' (tried .info/version, core/.info/version and include/rocm-core/rocm_version.h).' +
                  ' Pass -Dwheel_variant=rocm<X>_<Y>, e.g. -Dwheel_variant=rocm10_2.')
        endif
        wheel_variant = 'rocm' + rocm_version_parts[0] + '_' + rocm_version_parts[1]
        cuda_wheel_dir = 'nixl_' + wheel_variant
        message('ROCm version ' + rocm_version + '; Python package: ' + cuda_wheel_dir)
    endif

    # hipify-perl is shipped with ROCm and is required for all ROCm builds.
    hipify_cmd = find_program('hipify-perl')
    hipify_src = generator(hipify_cmd,
                           output : ['@BASENAME@_hip.cpp'],
                           arguments : ['@INPUT@', '@EXTRA_ARGS@', '@OUTPUT@'])
else
    rocm_dep = disabler()
endif

if cuda_dep.found() and rocm_dep.found()
    message('CUDA and ROCm/HIP are both available; NVIDIA and AMD plugin stacks may be built together when enabled.')
endif

# Check for etcd-cpp-api - use multiple methods for discovery
etcd_dep = dependency('etcd-cpp-api', required : false)
etcd_inc_path = get_option('etcd_inc_path')
etcd_lib_path = get_option('etcd_lib_path')
if not etcd_dep.found() and etcd_lib_path != ''
    etcd_lib = cpp.find_library('etcd-cpp-api', dirs: etcd_lib_path)
    if etcd_lib.found()
        if cpp.has_header('etcd/Client.hpp', args : '-I' + etcd_inc_path)
            etcd_inc = include_directories(etcd_inc_path, is_system: true)
            etcd_dep = declare_dependency(
                        include_directories : etcd_inc,
                        dependencies : etcd_lib)
        endif
    endif
endif

if etcd_dep.found()
    add_project_arguments('-DHAVE_ETCD', language: 'cpp')
else
    message('ETCD CPP API library not found, will disable etcd support')
endif

prefix_path = get_option('prefix')
prefix_inc = prefix_path + '/include'

ucx_path = get_option('ucx_path')
if ucx_path != ''
  ucx_lib_path = ucx_path + '/lib'
  ucx_inc_path = ucx_path + '/include'
  # Check if path is absolute
  if ucx_inc_path.startswith('/')
    ucx_dep = declare_dependency(
      link_args : ['-L' + ucx_lib_path, '-lucp', '-lucs', '-luct'],
      compile_args : ['-I' + ucx_inc_path])
  else
    ucx_dep = declare_dependency(
      link_args : ['-L' + ucx_lib_path, '-lucp', '-lucs', '-luct'],
      include_directories : include_directories(ucx_inc_path))
  endif
else
  ucx_dep = dependency('ucx', modules: ['ucx::ucs', 'ucx::ucp', 'ucx::uct'], required: false)
endif

have_ucx_err_handling_failover = false
if ucx_dep.found()
  have_ucx_err_handling_failover = cpp.has_header_symbol(
    'ucp/api/ucp.h', 'UCP_ERR_HANDLING_MODE_FAILOVER',
    dependencies: ucx_dep)
  if have_ucx_err_handling_failover
    add_project_arguments('-DHAVE_UCX_ERR_HANDLING_FAILOVER', language: 'cpp')
  endif
endif
message('UCX error-handling failover:', have_ucx_err_handling_failover)

libfabric_path = get_option('libfabric_path')
if libfabric_path != ''
  libfabric_lib_path = libfabric_path + '/lib'
  libfabric_inc_path = libfabric_path + '/include'
  # Check if path is absolute
  if libfabric_inc_path.startswith('/')
    libfabric_dep = declare_dependency(
      link_args : ['-L' + libfabric_lib_path, '-lfabric'],
      compile_args : ['-I' + libfabric_inc_path])
  else
    libfabric_dep = declare_dependency(
      link_args : ['-L' + libfabric_lib_path, '-lfabric'],
      include_directories : include_directories(libfabric_inc_path))
  endif
else
  libfabric_dep = dependency('libfabric', required: false)
endif

# DOCA KV (used by the DOCA_MEMOS plugin). These pkg-config files live in
# /opt/mellanox/doca/lib64/pkgconfig, which is normally added to PKG_CONFIG_PATH
# by /etc/profile.d when the DOCA SDK is installed.
doca_kv_dep = dependency('doca-kv', required: false)
doca_common_dep = dependency('doca-common', required: false)

# libb2 provides Blake2 for the DOCA_MEMOS optional string-to-128-bit key mode.
# Prefer pkg-config when present, but accept environments that only provide
# libb2 as a linkable system library.
libb2_dep = dependency('libb2', required: false)
if not libb2_dep.found()
    libb2_dep = cpp.find_library('b2', required: false)
endif

# The pkg-config components the SPDK plugin links; src/plugins/spdk/meson.build
# resolves this same list to build its link line. Detection and linking must
# agree: a component missing here but required there turns a clean "plugin
# skipped" into a hard configure failure. Note spdk_env_dpdk is deliberately
# absent — the plugin supplies its own implementation of SPDK's env interface.
spdk_pc_components = ['spdk_event_bdev', 'spdk_event_accel', 'spdk_init',
                      'spdk_bdev_malloc']
# spdk_syslibs is queried separately rather than as part of the closure above:
# it names the system and ISA-L libraries the SPDK archives depend on, which
# must land outside the --whole-archive group. It is still required, so it
# belongs in this gate.
spdk_gate_components = spdk_pc_components + ['spdk_syslibs']

# Where the SPDK .pc files live. An SPDK outside a default prefix is reachable
# only through spdk_library_path, so this gate has to search the same
# PKG_CONFIG_PATH that src/plugins/spdk/meson.build resolves the link line
# against; that subdir reads this variable instead of recomputing it.
# dependency() takes no env, so query pkg-config directly.
spdk_pc_env = {}
if get_option('spdk_library_path') != ''
    spdk_pc_env = {'PKG_CONFIG_PATH': get_option('spdk_library_path') / 'pkgconfig'}
endif

pkgconfig_prog = find_program('pkg-config', required: false)
spdk_dep_found = pkgconfig_prog.found()
foreach spdk_pc_component : spdk_gate_components
    if spdk_dep_found
        spdk_pc_probe = run_command(pkgconfig_prog, '--exists', spdk_pc_component,
                                    env: spdk_pc_env, check: false)
        spdk_dep_found = spdk_pc_probe.returncode() == 0
    endif
endforeach

# The .pc files carry per-library SO versions, not the SPDK release, so check
# the release from the headers. The plugin needs v26.05 for the NVMe KV
# opcodes and spdk_bdev_get_nvme_csi().
if spdk_dep_found
    spdk_version_args = []
    if get_option('spdk_include_path') != ''
        spdk_version_args += '-I' + get_option('spdk_include_path')
    else
        spdk_pc_cflags = run_command(pkgconfig_prog, '--cflags-only-I', spdk_pc_components,
                                     env: spdk_pc_env, check: true)
        spdk_version_args += spdk_pc_cflags.stdout().split()
    endif
    spdk_dep_found = cpp.compiles('''
        #include <spdk/version.h>
        #if SPDK_VERSION_MAJOR < 26 || (SPDK_VERSION_MAJOR == 26 && SPDK_VERSION_MINOR < 5)
        #error "SPDK v26.05 or later is required"
        #endif
        ''', args: spdk_version_args, name: 'SPDK >= v26.05')
endif

# UCX GPU device API detection
nvcc_prog = find_program('nvcc', required: false)
ucx_gpu_device_api_available = false
if ucx_dep.found() and cuda_dep.found() and nvcc_prog.found()
    cuda = meson.get_compiler('cuda')
    # TODO: Expose doca_gpunetio_dep through UCX
    have_gpu_side = cuda.compiles('''
            #include <ucp/api/device/ucp_device_impl.h>
            int main() { return 0; }
        ''', dependencies : [ucx_dep, doca_gpunetio_dep], args: nvcc_flags)

    have_host_side = cpp.has_function('ucp_device_remote_mem_list_create',
        prefix: '#include <ucp/api/device/ucp_host.h>',
        dependencies: ucx_dep)

    if have_gpu_side and have_host_side
        ucx_gpu_device_api_available = true
        add_project_arguments('-DHAVE_UCX_GPU_DEVICE_API', language: ['cpp', 'cuda'])
    endif

    summary({
    'UCX GPU Device API'    : ucx_gpu_device_api_available,
    'GPU-side compile'      : have_gpu_side,
    'Host-side compile'     : have_host_side,
    'nvcc available'        : nvcc_prog.found(),
    'DOCA GPUNETIO found'   : doca_gpunetio_dep.found(),
  }, section: 'UCX GPU Device API', bool_yn: true)
endif

# UCX SGL (scatter-gather list) API detection
if ucx_dep.found()
    have_ucx_sgl = cpp.has_type('ucp_dt_local_sgl_t',
        prefix: '#include <ucp/api/ucp.h>',
        dependencies: ucx_dep)
    if have_ucx_sgl
        add_project_arguments('-DHAVE_UCX_SGL_API', language: 'cpp')
    endif
endif

if get_option('disable_gds_backend')
    add_project_arguments('-DDISABLE_GDS_BACKEND', language: 'cpp')
endif

if get_option('disable_rocm_ais_backend')
    add_project_arguments('-DDISABLE_AIS_BACKEND', language: 'cpp')
endif

# ---- Tracing (nixl::trace) -------------------------------------------------
# Two gates: build/packaging (which backend plugins are built, as separate .so
# modules under src/plugins/tracing) and runtime (which built plugins the caller
# activates via NIXL_TRACE_BACKENDS / nsys auto-load). With with_trace=false the
# facade is not compiled at all.
nixl_trace_enabled = get_option('with_trace')
nixl_trace_nvtx_enabled = false

if nixl_trace_enabled
    # 'cuda' is only an enabled language when cuda_dep.found() (add_languages('CUDA')
    # above); passing it unconditionally breaks a non-CUDA with_trace configure.
    nixl_trace_arg_langs = ['cpp']
    if cuda_dep.found()
        nixl_trace_arg_langs += ['cuda']
    endif
    add_project_arguments('-DNIXL_TRACE_ENABLED', language: nixl_trace_arg_langs)

    requested_trace_backends = []
    foreach b : get_option('trace_backends').split(',')
        b_stripped = b.strip()
        if b_stripped != ''
            requested_trace_backends += [b_stripped]
        endif
    endforeach

    # NVTX: header-only; ships with the CUDA toolkit (nvtx3). Detect-then-disable
    # gracefully so non-CUDA / werror builds stay green. Built as a separately
    # loaded plugin (src/plugins/tracing/nvtx), not linked into libnixl; nvtx_inc_dep
    # is consumed there. PR7 structured payloads require nvToolsExtPayload.h (not
    # present in all CUDA toolkit images); skip the plugin when either header is absent.
    if 'nvtx' in requested_trace_backends
        if cuda_dep.found()
            nvtx_inc_dep = cuda_dep.partial_dependency(includes: true, compile_args: true)
            has_nvtx_base = cpp.has_header('nvtx3/nvToolsExt.h', dependencies: nvtx_inc_dep)
            has_nvtx_payload = cpp.has_header('nvtx3/nvToolsExtPayload.h', dependencies: nvtx_inc_dep)
            if has_nvtx_base and has_nvtx_payload
                nixl_trace_nvtx_enabled = true
                message('nixl::trace: NVTX backend plugin enabled (CUDA-bundled nvtx3 headers)')
            elif has_nvtx_base and not has_nvtx_payload
                warning('nixl::trace: nvtx requested but nvtx3/nvToolsExtPayload.h not found; NVTX backend disabled')
            else
                warning('nixl::trace: nvtx requested but nvtx3 headers not found; NVTX backend disabled')
            endif
        else
            warning('nixl::trace: nvtx requested but CUDA not found; NVTX backend disabled')
        endif
    endif

    summary({
        'Tracing facade'      : nixl_trace_enabled,
        'NVTX backend plugin' : nixl_trace_nvtx_enabled,
    }, section: 'Tracing', bool_yn: true)
endif

static_plugins = []

# Check for static plugins, then set compiler flags to enable
if get_option('static_plugins') != ''
    static_plugins = get_option('static_plugins').split(',')
    foreach p : static_plugins
        flagname = '-DSTATIC_PLUGIN_' + p
        add_project_arguments(flagname, language: 'cpp')
    endforeach
endif

# Define a specific plugin directory
plugin_install_dir = join_paths(get_option('libdir'), 'plugins')
plugin_build_dir = meson.current_build_dir()

# Add to global args so plugin managers can find it
if get_option('buildtype') == 'debug'
    add_project_arguments('-DNIXL_USE_PLUGIN_FILE="' + plugin_build_dir + '/pluginlist"',  language: 'cpp')
    plugfile = join_paths(plugin_build_dir, 'pluginlist')
    run_command('truncate', '-s 0', plugfile, check: true)
endif

# Search for Abseil dependencies in the system first.
# NOTE: Must stay after all add_project_arguments() calls, because the subproject
# fallback declares a build target and Meson forbids project arguments after that.
absl_base_dep = dependency('absl_base', required: false)
absl_log_dep = dependency('absl_log', required: false)
absl_log_initialize_dep = dependency('absl_log_initialize', required: false)
absl_flat_hash_map_dep = dependency('absl_flat_hash_map', required: false)
absl_status_dep = dependency('absl_status', required: false)
absl_statusor_dep = dependency('absl_statusor', required: false)
absl_strings_dep = dependency('absl_strings', required: false)
absl_synchronization_dep = dependency('absl_synchronization', required: false)
absl_time_dep = dependency('absl_time', required: false)

# A lookup can also resolve to the subproject's static archives, e.g. with
# --force-fallback-for=absl_base, so those must take the bundling path below too.
absl_use_subproject = absl_base_dep.type_name() == 'internal'
foreach dep : [absl_log_dep, absl_log_initialize_dep, absl_flat_hash_map_dep, absl_status_dep,
               absl_statusor_dep, absl_strings_dep, absl_synchronization_dep, absl_time_dep]
  absl_use_subproject = absl_use_subproject or not dep.found() or dep.type_name() == 'internal'
endforeach

if absl_use_subproject and absl_base_dep.found() and absl_base_dep.type_name() != 'internal'
  error('Your system Abseil is too old or incomplete: found absl_base but not all the components NIXL needs. ' +
        'Cannot fallback to subproject because that would result in a mix of Abseil versions at runtime. ' +
        'Please install a recent Abseil from source on your system and remove old libabsl & libabsl-dev packages, ' +
        'or use --force-fallback-for=absl_base to build with the bundled Abseil only.')
endif

if absl_use_subproject
  message('System Abseil missing required components or fallback forced; using subproject')
  abseil_proj = subproject('abseil-cpp')
  # The subproject only builds static archives. Each NIXL shared library linking
  # them would carry its own copy of Abseil's global state (e.g. the Mutex
  # deadlock detection graph), and the copies corrupt each other at runtime.
  # Bundle the archives into one shared library that all NIXL targets link.
  # absl_synchronization is not linked whole: the wrap does not build
  # absl/base/internal/tracing.cc, which absl::Notification and
  # absl::BlockingCounter need, so only take what the other components use.
  absl_static_libs = []
  foreach component : ['base', 'container', 'crc', 'debugging', 'flags', 'hash', 'log',
                       'numeric', 'profiling', 'status', 'strings', 'time']
    absl_static_libs += abseil_proj.get_variable('absl_' + component + '_lib')
  endforeach
  nixl_absl_lib = shared_library('nixl_absl',
      link_whole: absl_static_libs,
      link_with: abseil_proj.get_variable('absl_synchronization_lib'),
      install: true)
  absl_dep = declare_dependency(
      include_directories: abseil_proj.get_variable('absl_include_dir'),
      link_with: nixl_absl_lib)
  absl_log_dep = absl_dep
  absl_log_initialize_dep = absl_dep
  absl_flat_hash_map_dep = absl_dep
  absl_status_dep = absl_dep
  absl_statusor_dep = absl_dep
  absl_strings_dep = absl_dep
  absl_synchronization_dep = absl_dep
  absl_time_dep = absl_dep
  summary({'Abseil source': 'subproject'}, section: 'Dependencies')
else
  message('Using system Abseil dependencies')
  summary({'Abseil source': 'system'}, section: 'Dependencies')
endif

nixl_inc_dirs = include_directories('src/api/cpp', 'src/api/cpp/backend', 'src/infra', 'src/core', 'src/core/telemetry')
nixl_device_inc_dirs = include_directories('src/api/device')
plugins_inc_dirs = include_directories('src/plugins')
utils_inc_dirs = include_directories('src/utils')
# The generic GPU API includes the proxy wire protocol as
# <device/proxy/proxy_protocol.h>. Keep the narrower device include set for
# consumers that only need headers such as <gpu/device_types.cuh>.
nixl_device_api_inc_dirs = [nixl_device_inc_dirs, utils_inc_dirs]

subdir('src')
if get_option('build_nixl_ep_runtime')
  subdir('runtime/ep')
endif
if get_option('build_tests') and get_option('buildtype') != 'release'
  subdir('test')
endif

# nixl_ep currently lives under examples/device/ep. Build that subtree when
# either full examples are requested or nixl_ep is explicitly requested.
if get_option('build_examples') or get_option('build_nixl_ep')
    subdir('examples')
endif

if get_option('install_headers')
  install_headers('src/api/cpp/nixl.h', install_dir: prefix_inc)
  install_headers('src/api/cpp/nixl_types.h', install_dir: prefix_inc)
  install_headers('src/api/cpp/nixl_params.h', install_dir: prefix_inc)
  install_headers('src/api/cpp/nixl_notif.h', install_dir: prefix_inc)
  install_headers('src/api/cpp/nixl_descriptors.h', install_dir: prefix_inc)
  install_headers('src/api/cpp/nixl_monitor.h', install_dir: prefix_inc)
  install_headers('src/utils/serdes/serdes.h', install_dir: prefix_inc + '/utils/serdes')
  install_headers('src/utils/common/nixl_time.h', install_dir: prefix_inc + '/utils/common')
  install_headers('src/utils/common/nixl_log.h', install_dir: prefix_inc + '/utils/common')
  install_headers('src/api/cpp/backend/backend_engine.h', install_dir: prefix_inc + '/backend')
  install_headers('src/api/cpp/backend/backend_aux.h', install_dir: prefix_inc + '/backend')
  install_headers('src/api/cpp/backend/backend_xfer_descs.h', install_dir: prefix_inc + '/backend')
  install_headers('src/api/cpp/backend/backend_plugin.h', install_dir: prefix_inc + '/backend')
  install_headers('src/infra/mem_section.h', install_dir: prefix_inc)
  install_headers('src/core/telemetry/telemetry_event.h', install_dir: prefix_inc)

endif

# Doxygen documentation
if get_option('build_docs')
  doxygen = find_program('doxygen', required: false)
  if not doxygen.found()
    error('Doxygen not found, but documentation requested')
  endif

  docs_dir = join_paths(meson.current_build_dir(), 'docs')
  doxyfile = join_paths(meson.current_source_dir(), 'Doxyfile')
  doxygen_output_dir = join_paths(docs_dir, 'doxygen')

  # Create the output directory
  run_command('mkdir', '-p', doxygen_output_dir, check: true)

  # Configure Doxyfile with the correct output directory
  configure_file(
    input: doxyfile,
    output: 'Doxyfile.configured',
    configuration: {
      'DOXYGEN_OUTPUT_DIR': doxygen_output_dir,
    }
  )

  custom_target('docs',
    output: 'docs',
    command: [doxygen, join_paths(meson.current_build_dir(), 'Doxyfile.configured')],
    install: true,
    install_dir: join_paths(prefix_path),
    build_by_default: true
  )
endif
