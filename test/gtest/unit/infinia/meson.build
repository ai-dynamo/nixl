# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 DataDirect Networks, Inc.
# SPDX-License-Identifier: Apache-2.0

# The unit executable links libred_async.so directly. Since Infinia SDK 2.6
# libred_async.so's red_* symbols live in libred_sdk.so (its DT_NEEDED), so
# without libred_sdk the link cannot resolve them and fails. The shared plugin
# still builds - it resolves symbols at run time - so skip the unit tests only.
# Reuses infinia_red_sdk_found from src/plugins/infinia/meson.build.
if not infinia_red_sdk_found.found()
    message('INFINIA: libred_sdk.so not found; skipping gtest unit tests ' +
            'for the Infinia backend')
    subdir_done()
endif

infinia_unit_test_dep = declare_dependency(
    sources: ['infinia_batch_execution_mode.cpp'],
    include_directories: [
        nixl_inc_dirs,
        '../../../../src/plugins/infinia',
    ],
    dependencies: [
        infinia_backend_interface,
        infinia_dep,
    ],
)