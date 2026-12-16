/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <dlfcn.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/backend_engine.h"
#include "backend/backend_plugin.h"
#include "common.h"
#include "mocks/gmock_engine.h"
#include "nixl.h"
#include "plugin_manager.h"
#include "telemetry/telemetry_exporter.h"
#include "telemetry/telemetry_plugin.h"
#include "telemetry_event.h"

#if defined(NIXL_TRACE_ENABLED)
#include "tracing/api/trace_core_plugin.h"
#include "tracing/api/trace_plugin.h"
#include "tracing/core/trace_plugin_loader.h"
#endif

namespace gtest {
namespace cpu_suite {

    namespace {

        class tempDir {
        public:
            tempDir() {
                std::string tmpl = "/tmp/nixl_plugin_mgr_abi_test_XXXXXX";
                char *created = mkdtemp(tmpl.data());
                if (created == nullptr) {
                    throw std::runtime_error("mkdtemp failed for plugin manager test directory");
                }
                path_ = created;
            }

            ~tempDir() {
                std::error_code ec;
                std::filesystem::remove_all(path_, ec);
            }

            tempDir(const tempDir &) = delete;
            tempDir &
            operator=(const tempDir &) = delete;

            [[nodiscard]] const std::filesystem::path &
            path() const noexcept {
                return path_;
            }

            std::filesystem::path
            writeFile(std::string_view filename, std::string_view content) const {
                const auto file_path = path_ / filename;
                std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
                out.write(content.data(), static_cast<std::streamsize>(content.size()));
                out.close();
                return file_path;
            }

            std::filesystem::path
            createSymlink(std::string_view filename, const std::filesystem::path &target) const {
                const auto link_path = path_ / filename;
                std::filesystem::create_symlink(target, link_path);
                return link_path;
            }

        private:
            std::filesystem::path path_;
        };

        [[nodiscard]] std::string
        nextUniqueSuffix() {
            static std::atomic<uint64_t> counter{0};
            return std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
        }

        [[nodiscard]] bool
        containsName(const std::vector<std::string> &names, std::string_view target) {
            return std::find(names.begin(), names.end(), target) != names.end();
        }

        [[nodiscard]] size_t
        countName(const std::vector<std::string> &names, std::string_view target) {
            return static_cast<size_t>(std::count(names.begin(), names.end(), target));
        }

        [[nodiscard]] bool
        isStaticBackendPlugin(nixlPluginManager &pm, std::string_view plugin_name) {
            const auto &static_plugins = pm.getBackendStaticPlugins();
            return std::any_of(static_plugins.begin(),
                               static_plugins.end(),
                               [plugin_name](const nixlBackendStaticPluginInfo &info) {
                                   return info.name == plugin_name;
                               });
        }

        // Locate the already-loaded libnixl shared object so tests can exercise real dlopen()
        // paths (precedence, fallback, missing-symbol rejection) without compiling extra .so files.
        [[nodiscard]] std::optional<std::filesystem::path>
        findLoadedCoreSharedLibrary() {
            Dl_info info{};
            if (dladdr(reinterpret_cast<const void *>(&nixlPluginManager::getInstance), &info) ==
                    0 ||
                info.dli_fname == nullptr) {
                return std::nullopt;
            }

            const std::filesystem::path raw_candidate(info.dli_fname);
            std::error_code ec;
            const std::filesystem::path candidate = std::filesystem::canonical(raw_candidate, ec);
            if (ec || !std::filesystem::exists(candidate) ||
                candidate.filename().string().find("libnixl") == std::string::npos) {
                return std::nullopt;
            }

            void *handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
            if (handle == nullptr) {
                return std::nullopt;
            }
            dlclose(handle);
            return candidate;
        }

        class syntheticPluginHandle final : public nixlPluginHandle {
        public:
            syntheticPluginHandle(std::string name, std::string version)
                : nixlPluginHandle(nullptr),
                  name_(std::move(name)),
                  version_(std::move(version)) {}

            const char *
            getName() const override {
                return name_.c_str();
            }

            const char *
            getVersion() const override {
                return version_.c_str();
            }

        private:
            std::string name_;
            std::string version_;
        };

        struct loaderRecorderState {
            std::vector<std::string> paths;
            std::string rejectPrefix;
            int versionForCheck = NIXL_PLUGIN_API_VERSION;

            void
            reset() {
                paths.clear();
                rejectPrefix.clear();
                versionForCheck = NIXL_PLUGIN_API_VERSION;
            }
        };

        loaderRecorderState &
        globalLoaderRecorder() {
            static loaderRecorderState state;
            return state;
        }

        std::shared_ptr<const nixlPluginHandle>
        recordingCustomLoader(void *handle, const std::string &plugin_path) {
            auto &state = globalLoaderRecorder();
            state.paths.push_back(plugin_path);
            dlclose(handle);

            if (!state.rejectPrefix.empty() && plugin_path.rfind(state.rejectPrefix, 0) == 0) {
                return nullptr;
            }
            if (state.versionForCheck != NIXL_PLUGIN_API_VERSION) {
                return nullptr;
            }
            return std::make_shared<const syntheticPluginHandle>(plugin_path, "1.0.0");
        }

        class syntheticBackendEngine : public nixlBackendEngine {
        public:
            static std::atomic<int> liveInstances;

            explicit syntheticBackendEngine(const nixlBackendInitParams *init_params)
                : nixlBackendEngine(init_params,
                                    nixl_backend_capability_t::LOCAL |
                                        nixl_backend_capability_t::NOTIF |
                                        nixl_backend_capability_t::XFER_CANCEL) {
                liveInstances.fetch_add(1, std::memory_order_relaxed);
            }

            ~syntheticBackendEngine() override {
                liveInstances.fetch_sub(1, std::memory_order_relaxed);
            }

            nixl_status_t
            addParamForTest(const std::string &key, const std::string &value) {
                return setInitParam(key, value);
            }

            nixl_status_t
            readParamForTest(const std::string &key, std::string &value) const {
                return getInitParam(key, value);
            }

            nixl_mem_list_t
            getSupportedMems() const override {
                return {DRAM_SEG, FILE_SEG};
            }

            nixl_status_t
            registerMem(const nixlBlobDesc &, const nixl_mem_t &, nixlBackendMD *&) override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            deregisterMem(nixlBackendMD *) override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            connect(const std::string &) override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            disconnect(const std::string &) override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            unloadMD(nixlBackendMD *) override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            prepXfer(const nixl_xfer_op_t &,
                     const nixl_meta_dlist_t &,
                     const nixl_meta_dlist_t &,
                     const std::string &,
                     nixlBackendReqH *&,
                     const nixl_opt_b_args_t *) const override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            postXfer(const nixl_xfer_op_t &,
                     const nixl_meta_dlist_t &,
                     const nixl_meta_dlist_t &,
                     const std::string &,
                     nixlBackendReqH *&,
                     const nixl_opt_b_args_t *) const override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            checkXfer(nixlBackendReqH *) const override {
                return NIXL_SUCCESS;
            }

            nixl_status_t
            releaseReqH(nixlBackendReqH *) const override {
                return NIXL_SUCCESS;
            }
        };

        std::atomic<int> syntheticBackendEngine::liveInstances{0};

        class throwingBackendEngine final : public syntheticBackendEngine {
        public:
            explicit throwingBackendEngine(const nixlBackendInitParams *init_params)
                : syntheticBackendEngine(init_params) {
                throw std::runtime_error("synthetic engine initialization failure");
            }
        };

        class syntheticTelemetryExporter final : public nixlTelemetryExporter {
        public:
            explicit syntheticTelemetryExporter(
                const nixlTelemetryExporterInitParams &init_params) noexcept
                : nixlTelemetryExporter(init_params),
                  agentName_(init_params.agentName) {}

            nixl_status_t
            exportEvent(const nixlTelemetryEvent &event) override {
                events_.push_back(event);
                return NIXL_SUCCESS;
            }

            [[nodiscard]] const std::string &
            agentName() const noexcept {
                return agentName_;
            }

            [[nodiscard]] size_t
            eventCount() const noexcept {
                return events_.size();
            }

            [[nodiscard]] int
            batchBegins() const noexcept {
                return batchBegins_;
            }

            [[nodiscard]] int
            batchEnds() const noexcept {
                return batchEnds_;
            }

        private:
            void
            onBatchBegin() noexcept override {
                ++batchBegins_;
            }

            void
            onBatchEnd() noexcept override {
                ++batchEnds_;
            }

            std::string agentName_;
            std::vector<nixlTelemetryEvent> events_;
            int batchBegins_ = 0;
            int batchEnds_ = 0;
        };

        class throwingTelemetryExporter final : public nixlTelemetryExporter {
        public:
            explicit throwingTelemetryExporter(const nixlTelemetryExporterInitParams &init_params)
                : nixlTelemetryExporter(init_params) {
                throw std::runtime_error("synthetic telemetry exporter failure");
            }

            nixl_status_t
            exportEvent(const nixlTelemetryEvent &) override {
                return NIXL_SUCCESS;
            }
        };

        class bindFailedTelemetryExporter final : public nixlTelemetryExporter {
        public:
            explicit bindFailedTelemetryExporter(const nixlTelemetryExporterInitParams &init_params)
                : nixlTelemetryExporter(init_params) {
                throw nixlTelemetryBindFailed("synthetic bind failure");
            }

            nixl_status_t
            exportEvent(const nixlTelemetryEvent &) override {
                return NIXL_SUCCESS;
            }
        };

#if defined(NIXL_TRACE_ENABLED)
        class syntheticTraceBackend : public nixl::trace::TraceBackend {
        public:
            explicit syntheticTraceBackend(const nixlTraceBackendInitParams &init_params)
                : agentName_(init_params.agentName) {}

            [[nodiscard]] std::unique_ptr<nixl::trace::SpanBackend>
            beginSpan(nixl::trace::Name, nixl::trace::Kind) override {
                return nullptr;
            }

            void
            pushContext(const nixl::trace::TraceIdentity &) override {}

            void
            popContext() override {}

            [[nodiscard]] std::string_view
            name() const noexcept override {
                return agentName_;
            }

            void
            emitSpan(nixl::trace::Name,
                     nixl::trace::Kind,
                     const nixl::trace::TraceIdentity &,
                     nixlTime::us_t,
                     nixlTime::us_t,
                     std::span<const nixl::trace::Attribute>) override {}

            void
            emitEvent(nixl::trace::Name,
                      nixl::trace::Kind,
                      const nixl::trace::TraceIdentity &,
                      nixlTime::us_t,
                      std::span<const nixl::trace::Attribute>) override {}

            [[nodiscard]] std::unique_ptr<nixl::trace::SpanBackend>
            beginContextSpan(nixl::trace::Name,
                             nixl::trace::Kind,
                             const nixl::trace::TraceIdentity &) override {
                return nullptr;
            }

            void
            emitContextSpan(nixl::trace::Name,
                            nixl::trace::Kind,
                            const nixl::trace::TraceIdentity &,
                            nixlTime::us_t,
                            nixlTime::us_t,
                            std::span<const nixl::trace::Attribute>) override {}

        private:
            std::string agentName_;
        };

        class throwingTraceBackend final : public syntheticTraceBackend {
        public:
            explicit throwingTraceBackend(const nixlTraceBackendInitParams &init_params)
                : syntheticTraceBackend(init_params) {
                throw std::runtime_error("synthetic trace backend failure");
            }
        };
#endif

        class pluginManagerAbiTest : public testing::Test {
        protected:
            void
            SetUp() override {
                env_.unsetVar("NIXL_ETCD_ENDPOINTS");
                env_.unsetVar("NIXL_TCPSTORE_ENDPOINT");
                env_.unsetVar("NIXL_TELEMETRY_ENABLE");
                env_.addVar("NIXL_TRACE_BACKENDS", "");

                pmStateGuard_.emplace(nixlPluginManager::getInstance());
                globalLoaderRecorder().reset();
            }

            void
            TearDown() override {
                pmStateGuard_.reset();
            }

            ScopedEnv env_;
            std::optional<nixlPluginManager::unitTestStateGuard> pmStateGuard_;
        };

    } // namespace

    // -------------------------------------------------------------------------
    // 1. Plugin directory discovery, plugin list parsing, and precedence
    // -------------------------------------------------------------------------

    TEST_F(pluginManagerAbiTest, AddPluginDirectoryValidatesInputsAndFiltersFilenames) {
        auto &pm = nixlPluginManager::getInstance();

        {
            const LogIgnoreGuard lig_empty("Cannot add empty plugin directory");
            const LogMessageCounter empty_counter("Cannot add empty plugin directory");
            pm.addPluginDirectory("");
            EXPECT_GE(empty_counter.count(), 1U);
        }

        const tempDir dir1;
        const tempDir dir2;
        const auto regular_file = dir1.writeFile("not_a_directory.txt", "data");

        {
            const LogIgnoreGuard lig_missing("Plugin directory does not exist or is not readable");
            const LogMessageCounter missing_counter(
                "Plugin directory does not exist or is not readable");

            pm.addPluginDirectory("/nonexistent/nixl/cpu_suite/plugin_dir_xyz");
            pm.addPluginDirectory(regular_file.string());
            // addPluginDirectory expects a single directory path; colon-joined strings do not
            // exist on disk and must be rejected cleanly without crashing.
            pm.addPluginDirectory(dir1.path().string() + ":" + dir2.path().string());

            EXPECT_GE(missing_counter.count(), 3U);
        }

        // Prefix discovered backend name with "zz_test_cpu_suite_" so it sorts after real
        // uppercase plugins and never perturbs tests that inspect plugins.front().
        const std::string disc_name = "zz_test_cpu_suite_disc_filter_" + nextUniqueSuffix();
        dir1.writeFile("libplugin_" + disc_name + ".so", "placeholder");
        dir1.writeFile("unrelated.so", "placeholder");
        dir1.writeFile("libplugin_wrong_ext.txt", "placeholder");
        dir1.writeFile("libtelemetry_exporter_zz_test_cpu_suite_telem_only.so", "placeholder");

        pm.addPluginDirectory(dir1.path().string());

        const auto avail = pm.getAvailBackendPluginNames();
        EXPECT_EQ(countName(avail, disc_name), 1U);
        EXPECT_FALSE(containsName(avail, "unrelated"));
        EXPECT_FALSE(containsName(avail, "wrong_ext"));
        EXPECT_FALSE(containsName(avail, "zz_test_cpu_suite_telem_only"));

        // Discovery is deferred: the discovered file must not be marked loaded.
        const auto loaded = pm.getLoadedBackendPluginNames();
        EXPECT_FALSE(containsName(loaded, disc_name));

        // Re-adding the same directory is a safe no-op and does not duplicate entries.
        {
            const LogIgnoreGuard lig_dup("Plugin directory already registered");
            const LogMessageCounter dup_counter("Plugin directory already registered");
            pm.addPluginDirectory(dir1.path().string());
            EXPECT_GE(dup_counter.count(), 1U);
        }
        EXPECT_EQ(countName(pm.getAvailBackendPluginNames(), disc_name), 1U);
    }

    TEST_F(pluginManagerAbiTest, DiscoverPluginsFromListParsesCommentsTrimmingAndMissingPaths) {
        auto &pm = nixlPluginManager::getInstance();

        {
            const LogIgnoreGuard lig_open("Failed to open plugin list file");
            const LogMessageCounter open_counter("Failed to open plugin list file");
            pm.discoverPluginsFromList("/nonexistent/nixl/cpu_suite/pluginlist_xyz");
            EXPECT_GE(open_counter.count(), 1U);
        }

        const tempDir list_dir;
        const std::string suffix = nextUniqueSuffix();
        const std::string entry_a = "zz_test_cpu_suite_list_trimmed_" + suffix;
        const std::string entry_empty = "zz_test_cpu_suite_list_empty_path_" + suffix;
        const std::string list_content = "\n"
                                         "# Leading comment line\n"
                                         "malformed_entry_without_equals\n"
                                         "  \t" +
            entry_a + " \t = \t /nonexistent/nixl/cpu_suite/missing_a.so  \n" + entry_empty +
            " =   \t \n";
        const auto list_file = list_dir.writeFile("pluginlist", list_content);

        pm.discoverPluginsFromList(list_file.string());
        // Calling twice must remain idempotent with no duplicate entries.
        pm.discoverPluginsFromList(list_file.string());

        const auto avail = pm.getAvailBackendPluginNames();
        EXPECT_EQ(countName(avail, entry_a), 1U);
        EXPECT_EQ(countName(avail, entry_empty), 1U);
        EXPECT_FALSE(containsName(avail, "malformed_entry_without_equals"));
        EXPECT_FALSE(containsName(avail, "# Leading comment line"));

        const LogIgnoreGuard lig_missing("Plugin file does not exist");
        EXPECT_EQ(pm.loadBackendPlugin(entry_a), nullptr);
        EXPECT_EQ(pm.loadBackendPlugin(entry_empty), nullptr);
        EXPECT_EQ(pm.getBackendPlugin(entry_a), nullptr);
        EXPECT_EQ(pm.getBackendPlugin(entry_empty), nullptr);
    }

    TEST_F(pluginManagerAbiTest, AddPluginDirectoryPrecedenceFallbackAndCaching) {
        const auto core_so = findLoadedCoreSharedLibrary();
        if (!core_so.has_value()) {
            GTEST_SKIP() << "Could not locate a dlopen-able core shared library";
        }

        auto &pm = nixlPluginManager::getInstance();

        // Register both directories while empty so discovered_backend_plugins_ is untouched.
        const tempDir dir_low;
        const tempDir dir_high;
        pm.addPluginDirectory(dir_low.path().string());
        pm.addPluginDirectory(dir_high.path().string());

        constexpr const char *prefix = "libcpu_suite_prec_";
        const std::string suffix = nextUniqueSuffix();

        // 1. Precedence: dir_high was added after dir_low and is inserted at plugin_dirs_.begin().
        const std::string both_name = "zz_test_cpu_suite_both_" + suffix;
        const std::string both_filename = std::string(prefix) + both_name + ".so";
        const auto low_both = dir_low.createSymlink(both_filename, *core_so);
        const auto high_both = dir_high.createSymlink(both_filename, *core_so);
        (void)low_both;

        globalLoaderRecorder().reset();
        const auto handle1 = pm.loadPlugin(prefix, both_name, recordingCustomLoader);
        ASSERT_NE(handle1, nullptr);
        ASSERT_EQ(globalLoaderRecorder().paths.size(), 1U);
        EXPECT_EQ(globalLoaderRecorder().paths.front(), high_both.string());
        EXPECT_STREQ(handle1->getName(), high_both.c_str());

        // 2. Caching: second loadPlugin returns the cached handle without re-invoking loader.
        const auto handle2 = pm.loadPlugin(prefix, both_name, recordingCustomLoader);
        EXPECT_EQ(handle1.get(), handle2.get());
        EXPECT_EQ(globalLoaderRecorder().paths.size(), 1U);

        // 3. Fallback on corrupt higher-priority .so: dlopen fails on dir_high and falls back to
        //    dir_low cleanly without crashing.
        const std::string corrupt_fallback_name = "zz_test_cpu_suite_corrupt_fb_" + suffix;
        const std::string corrupt_fb_filename = std::string(prefix) + corrupt_fallback_name + ".so";
        dir_high.writeFile(corrupt_fb_filename, "not a valid shared object");
        const auto low_fb = dir_low.createSymlink(corrupt_fb_filename, *core_so);

        globalLoaderRecorder().reset();
        {
            const LogIgnoreGuard lig_dlopen("Failed to load plugin from");
            const auto fb_handle =
                pm.loadPlugin(prefix, corrupt_fallback_name, recordingCustomLoader);
            ASSERT_NE(fb_handle, nullptr);
            ASSERT_EQ(globalLoaderRecorder().paths.size(), 1U);
            EXPECT_EQ(globalLoaderRecorder().paths.front(), low_fb.string());
        }

        // 4. Fallback on rejected loader (e.g. stale ABI in dir_high, valid ABI in dir_low).
        const std::string abi_fb_name = "zz_test_cpu_suite_abi_fb_" + suffix;
        const std::string abi_fb_filename = std::string(prefix) + abi_fb_name + ".so";
        const auto low_abi_fb = dir_low.createSymlink(abi_fb_filename, *core_so);
        const auto high_abi_fb = dir_high.createSymlink(abi_fb_filename, *core_so);

        globalLoaderRecorder().reset();
        globalLoaderRecorder().rejectPrefix = dir_high.path().string();
        const auto abi_fb_handle = pm.loadPlugin(prefix, abi_fb_name, recordingCustomLoader);
        ASSERT_NE(abi_fb_handle, nullptr);
        ASSERT_EQ(globalLoaderRecorder().paths.size(), 2U);
        EXPECT_EQ(globalLoaderRecorder().paths[0], high_abi_fb.string());
        EXPECT_EQ(globalLoaderRecorder().paths[1], low_abi_fb.string());

        // 5. Rejected ABI does not poison loaded_plugins_ cache: a subsequent load with a valid
        //    ABI succeeds.
        const std::string retry_name = "zz_test_cpu_suite_abi_retry_" + suffix;
        const std::string retry_filename = std::string(prefix) + retry_name + ".so";
        const auto high_retry = dir_high.createSymlink(retry_filename, *core_so);

        globalLoaderRecorder().reset();
        globalLoaderRecorder().versionForCheck = NIXL_PLUGIN_API_VERSION - 1;
        EXPECT_EQ(pm.loadPlugin(prefix, retry_name, recordingCustomLoader), nullptr);
        EXPECT_EQ(globalLoaderRecorder().paths.size(), 1U);

        globalLoaderRecorder().versionForCheck = NIXL_PLUGIN_API_VERSION;
        const auto retry_handle = pm.loadPlugin(prefix, retry_name, recordingCustomLoader);
        ASSERT_NE(retry_handle, nullptr);
        EXPECT_STREQ(retry_handle->getName(), high_retry.c_str());
    }

    TEST_F(pluginManagerAbiTest, UnitTestStateGuardRestoresSingletonState) {
        auto &pm = nixlPluginManager::getInstance();
        const tempDir dir;
        const std::string suffix = nextUniqueSuffix();
        const std::string disc_name = "zz_test_cpu_suite_guard_disc_" + suffix;
        const std::string list_name = "zz_test_cpu_suite_guard_list_" + suffix;

        dir.writeFile("libplugin_" + disc_name + ".so", "placeholder");
        const auto list_file = dir.writeFile("pluginlist", list_name + "=/nonexistent/guard.so\n");

        {
            const nixlPluginManager::unitTestStateGuard inner_guard(pm);
            pm.addPluginDirectory(dir.path().string());
            pm.discoverPluginsFromList(list_file.string());

            const auto inside_avail = pm.getAvailBackendPluginNames();
            EXPECT_TRUE(containsName(inside_avail, disc_name));
            EXPECT_TRUE(containsName(inside_avail, list_name));
        }

        const auto after_avail = pm.getAvailBackendPluginNames();
        EXPECT_FALSE(containsName(after_avail, disc_name));
        EXPECT_FALSE(containsName(after_avail, list_name));

        // Re-adding the same directory after guard exit must succeed (not warn already registered).
        const LogMessageCounter dup_counter("Plugin directory already registered");
        pm.addPluginDirectory(dir.path().string());
        EXPECT_EQ(dup_counter.count(), 0U);
    }

    // -------------------------------------------------------------------------
    // 2. Corrupted, truncated, non-ELF, and missing-symbol .so handling
    // -------------------------------------------------------------------------

    TEST_F(pluginManagerAbiTest, CorruptedAndTruncatedSharedObjectsFailGracefully) {
        auto &pm = nixlPluginManager::getInstance();

        // Add temp dir while empty so corrupt filenames are not added to
        // discovered_backend_plugins_.
        const tempDir corrupt_dir;
        pm.addPluginDirectory(corrupt_dir.path().string());

        corrupt_dir.writeFile("libplugin_zz_test_cpu_suite_corrupt_text.so",
                              "not an ELF shared object");
        corrupt_dir.writeFile("libplugin_zz_test_cpu_suite_corrupt_empty.so", "");
        corrupt_dir.writeFile("libplugin_zz_test_cpu_suite_corrupt_trunc_elf.so",
                              std::string_view("\x7f"
                                               "ELF\x02\x01\x01\x00",
                                               8));
        corrupt_dir.writeFile("libtelemetry_exporter_zz_test_cpu_suite_corrupt_telem.so",
                              "corrupted telemetry plugin");
        corrupt_dir.writeFile("libcpu_suite_corrupt_zz_test_cpu_suite_custom.so",
                              "corrupted custom plugin");
#if defined(NIXL_TRACE_ENABLED)
        corrupt_dir.writeFile("libtrace_backend_zz_test_cpu_suite_corrupt_tb.so",
                              "corrupted trace backend");
        corrupt_dir.writeFile("libtrace_zz_test_cpu_suite_corrupt_tc.so", "corrupted trace core");
#endif

        const LogIgnoreGuard lig_dlopen("Failed to load plugin from");
        const LogIgnoreGuard lig_missing("Plugin file does not exist");

        const std::vector<std::string> corrupt_backends = {
            "zz_test_cpu_suite_corrupt_text",
            "zz_test_cpu_suite_corrupt_empty",
            "zz_test_cpu_suite_corrupt_trunc_elf",
        };

        for (const auto &name : corrupt_backends) {
            EXPECT_EQ(pm.loadBackendPlugin(name), nullptr);
            EXPECT_EQ(pm.getBackendPlugin(name), nullptr);
            EXPECT_FALSE(containsName(pm.getLoadedBackendPluginNames(), name));

            nixl_mem_list_t mems;
            nixl_b_params_t params;
            EXPECT_EQ(pm.getBackendParams(name, mems, params), NIXL_ERR_NOT_FOUND);
        }

        EXPECT_EQ(pm.loadTelemetryPlugin("zz_test_cpu_suite_corrupt_telem"), nullptr);
        EXPECT_EQ(pm.getTelemetryPlugin("zz_test_cpu_suite_corrupt_telem"), nullptr);
        EXPECT_FALSE(
            containsName(pm.getLoadedTelemetryPluginNames(), "zz_test_cpu_suite_corrupt_telem"));

        globalLoaderRecorder().reset();
        EXPECT_EQ(pm.loadPlugin(
                      "libcpu_suite_corrupt_", "zz_test_cpu_suite_custom", recordingCustomLoader),
                  nullptr);
        EXPECT_TRUE(globalLoaderRecorder().paths.empty());

#if defined(NIXL_TRACE_ENABLED)
        EXPECT_EQ(nixl::trace::loadTracePlugin("zz_test_cpu_suite_corrupt_tb"), nullptr);
        EXPECT_EQ(nixl::trace::loadTraceCorePlugin("zz_test_cpu_suite_corrupt_tc"), nullptr);
#endif
    }

    TEST_F(pluginManagerAbiTest, ValidSharedObjectMissingInitSymbolIsRejectedAcrossLoaders) {
        const auto core_so = findLoadedCoreSharedLibrary();
        if (!core_so.has_value()) {
            GTEST_SKIP() << "Could not locate a dlopen-able core shared library";
        }

        auto &pm = nixlPluginManager::getInstance();

        // Add temp dir while empty to keep discovered_backend_plugins_ clean.
        const tempDir nosym_dir;
        pm.addPluginDirectory(nosym_dir.path().string());

        constexpr const char *nosym_name = "zz_test_cpu_suite_nosym";
        nosym_dir.createSymlink(std::string("libplugin_") + nosym_name + ".so", *core_so);
        nosym_dir.createSymlink(std::string("libtelemetry_exporter_") + nosym_name + ".so",
                                *core_so);
#if defined(NIXL_TRACE_ENABLED)
        nosym_dir.createSymlink(std::string("libtrace_backend_") + nosym_name + ".so", *core_so);
        nosym_dir.createSymlink(std::string("libtrace_") + nosym_name + ".so", *core_so);
#endif

        const LogIgnoreGuard lig_missing("Plugin file does not exist");

        {
            const LogIgnoreGuard lig_sym("Failed to find nixl_plugin_init");
            const LogMessageCounter sym_counter("Failed to find nixl_plugin_init");
            EXPECT_EQ(pm.loadBackendPlugin(nosym_name), nullptr);
            EXPECT_GE(sym_counter.count(), 1U);
            EXPECT_EQ(pm.getBackendPlugin(nosym_name), nullptr);
            EXPECT_FALSE(containsName(pm.getLoadedBackendPluginNames(), nosym_name));
        }

        {
            const LogIgnoreGuard lig_sym("Failed to find nixl_telemetry_plugin_init");
            const LogMessageCounter sym_counter("Failed to find nixl_telemetry_plugin_init");
            EXPECT_EQ(pm.loadTelemetryPlugin(nosym_name), nullptr);
            EXPECT_GE(sym_counter.count(), 1U);
            EXPECT_EQ(pm.getTelemetryPlugin(nosym_name), nullptr);
            EXPECT_FALSE(containsName(pm.getLoadedTelemetryPluginNames(), nosym_name));
        }

#if defined(NIXL_TRACE_ENABLED)
        {
            const LogIgnoreGuard lig_sym("Failed to find nixl_trace_plugin_init");
            const LogMessageCounter sym_counter("Failed to find nixl_trace_plugin_init");
            EXPECT_EQ(nixl::trace::loadTracePlugin(nosym_name), nullptr);
            EXPECT_GE(sym_counter.count(), 1U);
        }

        {
            const LogIgnoreGuard lig_sym("Failed to find nixl_trace_core_plugin_init");
            const LogMessageCounter sym_counter("Failed to find nixl_trace_core_plugin_init");
            EXPECT_EQ(nixl::trace::loadTraceCorePlugin(nosym_name), nullptr);
            EXPECT_GE(sym_counter.count(), 1U);
        }
#endif
    }

    // -------------------------------------------------------------------------
    // 3. Backend plugin handle, creator, static vs dynamic resolution, and ABI
    // -------------------------------------------------------------------------

    TEST_F(pluginManagerAbiTest, BackendPluginHandleNullSafetyAndCreatorLifecycle) {
        EXPECT_EQ(NIXL_PLUGIN_API_VERSION, 4);

        // Null plugin pointer falls back safely on all methods.
        const nixlBackendPluginHandle null_handle(nullptr, nullptr);
        EXPECT_STREQ(null_handle.getName(), "unknown");
        EXPECT_STREQ(null_handle.getVersion(), "unknown");
        EXPECT_TRUE(null_handle.getBackendOptions().empty());
        EXPECT_TRUE(null_handle.getBackendMems().empty());

        nixl_b_params_t init_custom_params = {{"init_k", "init_v"}};
        nixlBackendInitParams init_params{};
        init_params.localAgent = "SyntheticAgent";
        init_params.type = "TEST_CPU_SUITE_SYNTH";
        init_params.customParams = &init_custom_params;
        EXPECT_EQ(null_handle.createEngine(&init_params), nullptr);
        null_handle.destroyEngine(nullptr);

        // Plugin struct with null function pointers falls back safely too.
        nixlBackendPlugin empty_callbacks{
            NIXL_PLUGIN_API_VERSION, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        const nixlBackendPluginHandle empty_cb_handle(nullptr, &empty_callbacks);
        EXPECT_STREQ(empty_cb_handle.getName(), "unknown");
        EXPECT_STREQ(empty_cb_handle.getVersion(), "unknown");
        EXPECT_TRUE(empty_cb_handle.getBackendOptions().empty());
        EXPECT_TRUE(empty_cb_handle.getBackendMems().empty());
        EXPECT_EQ(empty_cb_handle.createEngine(&init_params), nullptr);

        // Valid synthetic plugin built via nixlBackendPluginCreator<T>.
        const nixl_b_params_t default_opts = {{"opt_a", "1"}, {"opt_b", "true"}};
        const nixl_mem_list_t default_mems = {DRAM_SEG, FILE_SEG};
        nixlBackendPlugin *synth_plugin = nixlBackendPluginCreator<syntheticBackendEngine>::create(
            NIXL_PLUGIN_API_VERSION, "TEST_CPU_SUITE_SYNTH", "2.3.4", default_opts, default_mems);
        ASSERT_NE(synth_plugin, nullptr);
        EXPECT_EQ(synth_plugin->api_version, NIXL_PLUGIN_API_VERSION);

        const nixlBackendPluginHandle synth_handle(nullptr, synth_plugin);
        EXPECT_STREQ(synth_handle.getName(), "TEST_CPU_SUITE_SYNTH");
        EXPECT_STREQ(synth_handle.getVersion(), "2.3.4");
        EXPECT_EQ(synth_handle.getBackendOptions(), default_opts);
        EXPECT_EQ(synth_handle.getBackendMems(), default_mems);

        syntheticBackendEngine::liveInstances.store(0, std::memory_order_relaxed);
        nixlBackendEngine *raw_engine = synth_handle.createEngine(&init_params);
        ASSERT_NE(raw_engine, nullptr);
        EXPECT_EQ(syntheticBackendEngine::liveInstances.load(std::memory_order_relaxed), 1);
        EXPECT_EQ(raw_engine->getType(), "TEST_CPU_SUITE_SYNTH");
        EXPECT_EQ(raw_engine->getCustomParams(), init_custom_params);
        EXPECT_EQ(raw_engine->getSupportedMems(), default_mems);
        EXPECT_EQ(raw_engine->getCapabilities(),
                  nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::NOTIF |
                      nixl_backend_capability_t::XFER_CANCEL);

        auto *typed_engine = dynamic_cast<syntheticBackendEngine *>(raw_engine);
        ASSERT_NE(typed_engine, nullptr);
        EXPECT_EQ(typed_engine->addParamForTest("extra_k", "extra_v"), NIXL_SUCCESS);
        EXPECT_EQ(typed_engine->addParamForTest("extra_k", "dup_v"), NIXL_ERR_NOT_ALLOWED);
        std::string fetched;
        EXPECT_EQ(typed_engine->readParamForTest("extra_k", fetched), NIXL_SUCCESS);
        EXPECT_EQ(fetched, "extra_v");
        EXPECT_EQ(typed_engine->readParamForTest("missing_k", fetched), NIXL_ERR_INVALID_PARAM);

        synth_handle.destroyEngine(nullptr);
        EXPECT_EQ(syntheticBackendEngine::liveInstances.load(std::memory_order_relaxed), 1);
        synth_handle.destroyEngine(raw_engine);
        EXPECT_EQ(syntheticBackendEngine::liveInstances.load(std::memory_order_relaxed), 0);

        // Throwing engine constructor is caught by nixlBackendPluginCreator and returns nullptr.
        nixlBackendPlugin *throwing_plugin =
            nixlBackendPluginCreator<throwingBackendEngine>::create(
                NIXL_PLUGIN_API_VERSION, "TEST_CPU_SUITE_THROW", "0.1.0", {}, {DRAM_SEG});
        ASSERT_NE(throwing_plugin, nullptr);
        const nixlBackendPluginHandle throwing_handle(nullptr, throwing_plugin);
        const LogIgnoreGuard lig_create("Failed to create engine");
        EXPECT_EQ(throwing_handle.createEngine(&init_params), nullptr);
        EXPECT_EQ(syntheticBackendEngine::liveInstances.load(std::memory_order_relaxed), 0);
    }

    TEST_F(pluginManagerAbiTest, StaticPluginsArePreloadedAndProtectedFromUnload) {
        auto &pm = nixlPluginManager::getInstance();

        // Built-in static telemetry plugins BUFFER and NOP are always pre-registered.
        const auto &static_telem = pm.getTelemetryStaticPlugins();
        std::unordered_set<std::string> static_telem_names;
        for (const auto &info : static_telem) {
            EXPECT_FALSE(info.name.empty());
            EXPECT_NE(info.createFunc, nullptr);
            static_telem_names.insert(info.name);
        }
        EXPECT_TRUE(static_telem_names.contains("BUFFER"));
        EXPECT_TRUE(static_telem_names.contains("NOP"));

        const auto loaded_telem = pm.getLoadedTelemetryPluginNames();
        EXPECT_TRUE(containsName(loaded_telem, "BUFFER"));
        EXPECT_TRUE(containsName(loaded_telem, "NOP"));

        const auto buf_get = pm.getTelemetryPlugin("BUFFER");
        const auto buf_load = pm.loadTelemetryPlugin("BUFFER");
        ASSERT_NE(buf_get, nullptr);
        EXPECT_EQ(buf_get.get(), buf_load.get());
        EXPECT_STREQ(buf_get->getName(), "buffer");
        EXPECT_STREQ(buf_get->getVersion(), "1.0.0");

        const auto nop_get = pm.getTelemetryPlugin("NOP");
        const auto nop_load = pm.loadTelemetryPlugin("NOP");
        ASSERT_NE(nop_get, nullptr);
        EXPECT_EQ(nop_get.get(), nop_load.get());
        EXPECT_STREQ(nop_get->getName(), "nop");
        EXPECT_STREQ(nop_get->getVersion(), "1.0.0");

        const nixlTelemetryExporterInitParams nop_init{
            .agentName = "PluginManagerAbiNopAgent",
            .maxEventsBuffered = 64,
        };
        auto nop_exporter = nop_get->createExporter(nop_init);
        ASSERT_NE(nop_exporter, nullptr);
        EXPECT_EQ(nop_exporter->getMaxEventsBuffered(), 64U);
        EXPECT_EQ(nop_exporter->exportEvent(
                      nixlTelemetryEvent(nixl_telemetry_event_type_t::AGENT_TX_BYTES, 1024)),
                  NIXL_SUCCESS);

        // Static backend plugins (when configured in the build) are preloaded and immune to
        // unloadBackendPluginForUnitTest().
        for (const auto &info : pm.getBackendStaticPlugins()) {
            EXPECT_FALSE(info.name.empty());
            EXPECT_NE(info.createFunc, nullptr);
            EXPECT_NE(pm.getBackendPlugin(info.name), nullptr);
            EXPECT_TRUE(containsName(pm.getLoadedBackendPluginNames(), info.name));
            EXPECT_TRUE(containsName(pm.getAvailBackendPluginNames(), info.name));

            pm.unloadBackendPluginForUnitTest(info.name);
            EXPECT_NE(pm.getBackendPlugin(info.name), nullptr);
        }

        // Unloading a nonexistent plugin is a safe no-op.
        pm.unloadBackendPluginForUnitTest("NONEXISTENT_CPU_SUITE_PLUGIN_XYZ");
    }

    TEST_F(pluginManagerAbiTest, DynamicMockBackendLifecycleMissingAndStalePluginHandling) {
        auto &pm = nixlPluginManager::getInstance();
        const std::string mock_name = GetMockBackendName();

        // Dynamic MOCK_BACKEND loads, caches the same handle, avoids duplicates in available list,
        // and cleanly unloads and reloads.
        const auto handle1 = pm.loadBackendPlugin(mock_name);
        ASSERT_NE(handle1, nullptr);
        EXPECT_STREQ(handle1->getName(), mock_name.c_str());
        EXPECT_STREQ(handle1->getVersion(), "0.0.1");

        const auto handle2 = pm.loadBackendPlugin(mock_name);
        EXPECT_EQ(handle1.get(), handle2.get());
        EXPECT_EQ(pm.getBackendPlugin(mock_name).get(), handle1.get());
        EXPECT_EQ(countName(pm.getAvailBackendPluginNames(), mock_name), 1U);

        if (!isStaticBackendPlugin(pm, mock_name)) {
            pm.unloadBackendPluginForUnitTest(mock_name);
            EXPECT_EQ(pm.getBackendPlugin(mock_name), nullptr);
            EXPECT_FALSE(containsName(pm.getLoadedBackendPluginNames(), mock_name));
            EXPECT_EQ(countName(pm.getAvailBackendPluginNames(), mock_name), 1U);

            const auto reloaded = pm.loadBackendPlugin(mock_name);
            ASSERT_NE(reloaded, nullptr);
            EXPECT_STREQ(reloaded->getName(), mock_name.c_str());
        }

        // Missing plugin lookups return nullptr / NIXL_ERR_NOT_FOUND without polluting state.
        constexpr const char *missing_name = "NONEXISTENT_CPU_SUITE_PLUGIN_XYZ";
        {
            const LogIgnoreGuard lig_missing("Plugin file does not exist");
            EXPECT_EQ(pm.loadBackendPlugin(missing_name), nullptr);
            EXPECT_EQ(pm.getBackendPlugin(missing_name), nullptr);

            nixl_mem_list_t mems;
            nixl_b_params_t params;
            EXPECT_EQ(pm.getBackendParams(missing_name, mems, params), NIXL_ERR_NOT_FOUND);
        }

        // If MOCK_STALE_BACKEND is discovered (from the build pluginlist), loading it must fail
        // cleanly due to ABI mismatch (or unbuilt binary) without entering the loaded cache.
        if (containsName(pm.getAvailBackendPluginNames(), "MOCK_STALE_BACKEND")) {
            const LogIgnoreGuard lig_mismatch("Plugin API version mismatch");
            const LogIgnoreGuard lig_missing("Plugin file does not exist");
            EXPECT_EQ(pm.loadBackendPlugin("MOCK_STALE_BACKEND"), nullptr);
            EXPECT_EQ(pm.getBackendPlugin("MOCK_STALE_BACKEND"), nullptr);
            EXPECT_FALSE(containsName(pm.getLoadedBackendPluginNames(), "MOCK_STALE_BACKEND"));

            nixl_mem_list_t mems;
            nixl_b_params_t params;
            EXPECT_EQ(pm.getBackendParams("MOCK_STALE_BACKEND", mems, params), NIXL_ERR_NOT_FOUND);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Telemetry and trace plugin ABI & handle contracts
    // -------------------------------------------------------------------------

    TEST_F(pluginManagerAbiTest, TelemetryPluginHandleAndCreatorAbiContracts) {
        EXPECT_EQ(static_cast<unsigned int>(nixl_telemetry_plugin_api_version::V1), 1U);
        EXPECT_EQ(static_cast<unsigned int>(nixl_telemetry_plugin_api_version::V2), 2U);
        EXPECT_EQ(static_cast<unsigned int>(nixl_telemetry_plugin_api_version::V3), 3U);
        EXPECT_EQ(NIXL_TELEMETRY_PLUGIN_API_VERSION, nixl_telemetry_plugin_api_version::V3);

        const nixlTelemetryExporterInitParams init_params{
            .agentName = "TelemAbiAgent",
            .maxEventsBuffered = 32,
        };

        // Null plugin and null creator function both fall back safely.
        const nixlTelemetryPluginHandle null_handle(nullptr, nullptr);
        EXPECT_STREQ(null_handle.getName(), "unknown");
        EXPECT_STREQ(null_handle.getVersion(), "unknown");
        EXPECT_EQ(null_handle.createExporter(init_params), nullptr);

        nixlTelemetryPlugin null_creator_plugin(
            NIXL_TELEMETRY_PLUGIN_API_VERSION, "null_creator", "0.1.0", nullptr);
        const nixlTelemetryPluginHandle null_creator_handle(nullptr, &null_creator_plugin);
        EXPECT_STREQ(null_creator_handle.getName(), "null_creator");
        EXPECT_STREQ(null_creator_handle.getVersion(), "0.1.0");
        EXPECT_EQ(null_creator_handle.createExporter(init_params), nullptr);

        // Valid exporter built via nixlTelemetryPluginCreator<T>.
        nixlTelemetryPlugin *synth_plugin =
            nixlTelemetryPluginCreator<syntheticTelemetryExporter>::create(
                NIXL_TELEMETRY_PLUGIN_API_VERSION, "cpu_suite_telem", "1.2.3");
        ASSERT_NE(synth_plugin, nullptr);
        EXPECT_EQ(synth_plugin->api_version, NIXL_TELEMETRY_PLUGIN_API_VERSION);

        const nixlTelemetryPluginHandle synth_handle(nullptr, synth_plugin);
        EXPECT_STREQ(synth_handle.getName(), "cpu_suite_telem");
        EXPECT_STREQ(synth_handle.getVersion(), "1.2.3");

        auto exporter = synth_handle.createExporter(init_params);
        ASSERT_NE(exporter, nullptr);
        auto *typed = dynamic_cast<syntheticTelemetryExporter *>(exporter.get());
        ASSERT_NE(typed, nullptr);
        EXPECT_EQ(typed->agentName(), "TelemAbiAgent");
        EXPECT_EQ(typed->getMaxEventsBuffered(), 32U);

        exporter->withBatch([&]() {
            EXPECT_EQ(exporter->exportEvent(
                          nixlTelemetryEvent(nixl_telemetry_event_type_t::AGENT_RX_BYTES, 512)),
                      NIXL_SUCCESS);
        });
        EXPECT_EQ(typed->eventCount(), 1U);
        EXPECT_EQ(typed->batchBegins(), 1);
        EXPECT_EQ(typed->batchEnds(), 1);

        // Generic std::exception is caught and converted to nullptr.
        nixlTelemetryPlugin *throwing_plugin =
            nixlTelemetryPluginCreator<throwingTelemetryExporter>::create(
                NIXL_TELEMETRY_PLUGIN_API_VERSION, "cpu_suite_throw_telem", "0.1.0");
        ASSERT_NE(throwing_plugin, nullptr);
        const nixlTelemetryPluginHandle throwing_handle(nullptr, throwing_plugin);
        {
            const LogIgnoreGuard lig_exp("Failed to create exporter");
            EXPECT_EQ(throwing_handle.createExporter(init_params), nullptr);
        }

        // nixlTelemetryBindFailed must propagate out of createExporter per ABI contract.
        nixlTelemetryPlugin *bind_failed_plugin =
            nixlTelemetryPluginCreator<bindFailedTelemetryExporter>::create(
                NIXL_TELEMETRY_PLUGIN_API_VERSION, "cpu_suite_bind_fail_telem", "0.1.0");
        ASSERT_NE(bind_failed_plugin, nullptr);
        const nixlTelemetryPluginHandle bind_failed_handle(nullptr, bind_failed_plugin);
        EXPECT_THROW((void)bind_failed_handle.createExporter(init_params), nixlTelemetryBindFailed);

        // Missing telemetry plugin lookups fail cleanly.
        auto &pm = nixlPluginManager::getInstance();
        const LogIgnoreGuard lig_missing("Plugin file does not exist");
        EXPECT_EQ(pm.getTelemetryPlugin("NONEXISTENT_CPU_SUITE_TELEM_XYZ"), nullptr);
        EXPECT_EQ(pm.loadTelemetryPlugin("NONEXISTENT_CPU_SUITE_TELEM_XYZ"), nullptr);
    }

#if defined(NIXL_TRACE_ENABLED)
    TEST_F(pluginManagerAbiTest, TracePluginHandlesCreatorsAndAbsentPluginLoading) {
        EXPECT_EQ(static_cast<unsigned int>(nixl_trace_plugin_api_version::V1), 1U);
        EXPECT_EQ(static_cast<unsigned int>(nixl_trace_plugin_api_version::V2), 2U);
        EXPECT_EQ(static_cast<unsigned int>(nixl_trace_plugin_api_version::V3), 3U);
        EXPECT_EQ(static_cast<unsigned int>(nixl_trace_core_api_version::V1), 1U);

        const nixlTraceBackendInitParams trace_init{.agentName = "TraceAbiAgent"};

        // Trace backend handle null safety.
        const nixlTracePluginHandle null_trace_handle(nullptr, nullptr);
        EXPECT_STREQ(null_trace_handle.getName(), "unknown");
        EXPECT_STREQ(null_trace_handle.getVersion(), "unknown");
        EXPECT_EQ(null_trace_handle.createBackend(trace_init), nullptr);

        nixlTracePlugin *synth_trace = nixlTracePluginCreator<syntheticTraceBackend>::create(
            nixl_trace_plugin_api_version::V3, "cpu_suite_trace", "3.0.0");
        ASSERT_NE(synth_trace, nullptr);
        EXPECT_EQ(synth_trace->api_version, nixl_trace_plugin_api_version::V3);

        const nixlTracePluginHandle synth_trace_handle(nullptr, synth_trace);
        EXPECT_STREQ(synth_trace_handle.getName(), "cpu_suite_trace");
        EXPECT_STREQ(synth_trace_handle.getVersion(), "3.0.0");

        auto backend = synth_trace_handle.createBackend(trace_init);
        ASSERT_NE(backend, nullptr);
        EXPECT_EQ(backend->name(), "TraceAbiAgent");

        // Throwing trace backend constructor is caught and converted to nullptr.
        nixlTracePlugin *throwing_trace = nixlTracePluginCreator<throwingTraceBackend>::create(
            nixl_trace_plugin_api_version::V3, "cpu_suite_throw_trace", "0.1.0");
        ASSERT_NE(throwing_trace, nullptr);
        const nixlTracePluginHandle throwing_trace_handle(nullptr, throwing_trace);
        {
            const LogIgnoreGuard lig_trace("Failed to create trace backend");
            EXPECT_EQ(throwing_trace_handle.createBackend(trace_init), nullptr);
        }

        // Trace core handle null safety and fixed identity strings.
        const nixlTraceCorePluginHandle null_core_handle(nullptr, nullptr);
        EXPECT_STREQ(null_core_handle.getName(), "core");
        EXPECT_STREQ(null_core_handle.getVersion(), "1");
        EXPECT_EQ(null_core_handle.createTracer(nixlTraceCoreConfig{"TraceAbiAgent", {}, 1.0}),
                  nullptr);

        nixlTraceCorePlugin null_creator_core{nixl_trace_core_api_version::V1, nullptr};
        const nixlTraceCorePluginHandle null_creator_core_handle(nullptr, &null_creator_core);
        EXPECT_EQ(
            null_creator_core_handle.createTracer(nixlTraceCoreConfig{"TraceAbiAgent", {}, 1.0}),
            nullptr);

        // Absent trace backend and trace core plugins fail cleanly.
        EXPECT_EQ(nixl::trace::loadTracePlugin("zz_test_cpu_suite_absent_trace"), nullptr);
        EXPECT_EQ(nixl::trace::loadTraceCorePlugin("zz_test_cpu_suite_absent_core"), nullptr);
    }
#endif

    // -------------------------------------------------------------------------
    // 5. nixlAgent plugin discovery, params, capabilities, and backend creation
    // -------------------------------------------------------------------------

    TEST_F(pluginManagerAbiTest, AgentGetAvailPluginsAndGetPluginParamsBehavior) {
        auto &pm = nixlPluginManager::getInstance();
        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;
        nixlAgent agent("PluginQueryAgent", cfg);

        // getAvailPlugins overwrites any stale caller-provided entries and avoids duplicates.
        std::vector<nixl_backend_t> plugins = {"STALE_PREEXISTING_ENTRY"};
        ASSERT_EQ(agent.getAvailPlugins(plugins), NIXL_SUCCESS);
        EXPECT_FALSE(containsName(plugins, "STALE_PREEXISTING_ENTRY"));
        EXPECT_TRUE(containsName(plugins, GetMockBackendName()));

        const std::unordered_set<nixl_backend_t> unique_plugins(plugins.begin(), plugins.end());
        EXPECT_EQ(unique_plugins.size(), plugins.size());

        // Nonexistent plugin returns NIXL_ERR_NOT_FOUND.
        {
            const LogIgnoreGuard lig_missing("Plugin file does not exist");
            nixl_mem_list_t mems = {DRAM_SEG};
            nixl_b_params_t params = {{"stale", "val"}};
            EXPECT_EQ(agent.getPluginParams("NONEXISTENT_CPU_SUITE_PLUGIN_XYZ", mems, params),
                      NIXL_ERR_NOT_FOUND);
        }

        // getPluginParams overwrites output containers and does not permanently cache an
        // unloaded dynamic plugin in loaded_backend_plugins_.
        const bool mock_is_static = isStaticBackendPlugin(pm, GetMockBackendName());
        if (!mock_is_static) {
            pm.unloadBackendPluginForUnitTest(GetMockBackendName());
            ASSERT_EQ(pm.getBackendPlugin(GetMockBackendName()), nullptr);
        }

        nixl_mem_list_t mems = {VRAM_SEG};
        nixl_b_params_t params = {{"stale_key", "stale_value"}};
        ASSERT_EQ(agent.getPluginParams(GetMockBackendName(), mems, params), NIXL_SUCCESS);
        EXPECT_TRUE(mems.empty());
        EXPECT_TRUE(params.empty());
        if (!mock_is_static) {
            EXPECT_EQ(pm.getBackendPlugin(GetMockBackendName()), nullptr);
        }
    }

    TEST_F(pluginManagerAbiTest, AgentCreateBackendGetBackendParamsAndCapabilities) {
        using testing::Return;

        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;

        testing::NiceMock<mocks::GMockBackendEngine> gmock_engine;
        ON_CALL(gmock_engine, supportsRemote()).WillByDefault(Return(false));
        ON_CALL(gmock_engine, supportsLocal()).WillByDefault(Return(true));
        ON_CALL(gmock_engine, capabilities())
            .WillByDefault(Return(nixl_backend_capability_t::LOCAL |
                                  nixl_backend_capability_t::XFER_CANCEL |
                                  nixl_backend_capability_t::TRANSFORM));
        ON_CALL(gmock_engine, getSupportedMems())
            .WillByDefault(Return(nixl_mem_list_t{DRAM_SEG, FILE_SEG}));

        nixlAgent agent("BackendParamsAgent", cfg);

        // Null backend handle rejection.
        nixl_mem_list_t mems;
        nixl_b_params_t out_params;
        {
            const LogIgnoreGuard lig_null("backend handle is not provided");
            EXPECT_EQ(agent.getBackendParams(nullptr, mems, out_params), NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(agent.getBackendCapabilities(nullptr), nixl_backend_capability_t::NONE);
        }

        // Unknown backend type returns NIXL_ERR_NOT_FOUND and leaves handle untouched.
        nixlBackendH *missing_backend = nullptr;
        {
            const LogIgnoreGuard lig_missing("Plugin file does not exist");
            const LogIgnoreGuard lig_unsupported("unsupported backend");
            EXPECT_EQ(agent.createBackend("NONEXISTENT_CPU_SUITE_PLUGIN_XYZ", {}, missing_backend),
                      NIXL_ERR_NOT_FOUND);
            EXPECT_EQ(missing_backend, nullptr);
        }

        // Valid backend creation preserves custom parameters, supported mems, and capabilities.
        nixl_b_params_t create_params = {{"custom_key", "custom_value"}, {"mode", "cpu_test"}};
        gmock_engine.SetToParams(create_params);

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(agent.createBackend(GetMockBackendName(), create_params, backend), NIXL_SUCCESS);
        ASSERT_NE(backend, nullptr);

        ASSERT_EQ(agent.getBackendParams(backend, mems, out_params), NIXL_SUCCESS);
        EXPECT_EQ(mems, (nixl_mem_list_t{DRAM_SEG, FILE_SEG}));
        ASSERT_NE(out_params.find("custom_key"), out_params.end());
        EXPECT_EQ(out_params.at("custom_key"), "custom_value");
        ASSERT_NE(out_params.find("mode"), out_params.end());
        EXPECT_EQ(out_params.at("mode"), "cpu_test");

        EXPECT_EQ(agent.getBackendCapabilities(backend),
                  nixl_backend_capability_t::LOCAL | nixl_backend_capability_t::XFER_CANCEL |
                      nixl_backend_capability_t::TRANSFORM);
    }

    TEST_F(pluginManagerAbiTest, AgentCreateBackendRejectsInvalidRemoteBackendsAndRecovers) {
        using testing::_;
        using testing::Return;

        nixlAgentConfig cfg;
        cfg.useProgThread = false;
        cfg.useListenThread = false;

        testing::NiceMock<mocks::GMockBackendEngine> gmock_engine;
        nixlAgent agent("BackendValidationAgent", cfg);

        // 1. A remote-capable backend without NOTIF capability must be rejected.
        ON_CALL(gmock_engine, supportsRemote()).WillByDefault(Return(true));
        ON_CALL(gmock_engine, capabilities())
            .WillByDefault(Return(nixl_backend_capability_t::NONE));

        nixl_b_params_t params;
        gmock_engine.SetToParams(params);
        nixlBackendH *backend = nullptr;
        {
            const LogIgnoreGuard lig_no_notif("supportsRemote but not notifications");
            EXPECT_EQ(agent.createBackend(GetMockBackendName(), params, backend), NIXL_ERR_BACKEND);
            EXPECT_EQ(backend, nullptr);
        }

        // 2. A remote backend whose getConnInfo() fails propagates the error without registering.
        ON_CALL(gmock_engine, capabilities())
            .WillByDefault(Return(nixl_backend_capability_t::NOTIF));
        ON_CALL(gmock_engine, getConnInfo(_)).WillByDefault(Return(NIXL_ERR_BACKEND));
        {
            const LogIgnoreGuard lig_conn("failed to get connection info");
            EXPECT_EQ(agent.createBackend(GetMockBackendName(), params, backend), NIXL_ERR_BACKEND);
            EXPECT_EQ(backend, nullptr);
        }

        // 3. After failed attempts, the backend slot remains unused and valid creation succeeds.
        ON_CALL(gmock_engine, getConnInfo(_)).WillByDefault([](std::string &conn) {
            conn = "valid_mock_conn_info";
            return NIXL_SUCCESS;
        });
        ASSERT_EQ(agent.createBackend(GetMockBackendName(), params, backend), NIXL_SUCCESS);
        ASSERT_NE(backend, nullptr);
    }

} // namespace cpu_suite
} // namespace gtest
