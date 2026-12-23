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
#include "mock_codec.h"

#include "backend/backend_engine.h"
#include "backend/backend_plugin.h"
#include "codec_storage.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

namespace mocks {
namespace {

    constexpr char default_supported_ops[] = "compress_lossless,decompress_lossless";

    struct codecRequest : nixlBackendReqH {
        codecRequest(nixl_xfer_op_t op,
                     const nixlMetaDesc &local,
                     const nixlMetaDesc &remote,
                     nixl_xfer_track_flags_t track_flags)
            : op(op),
              local(local),
              remote(remote),
              trackFlags(track_flags) {}

        nixl_xfer_op_t op;
        nixlMetaDesc local;
        nixlMetaDesc remote;
        std::vector<nixlBasicDesc> aliased;
        size_t attempt = 0;
        size_t bytes = 0;
        nixl_xfer_track_flags_t trackFlags;
        nixl_status_t status = NIXL_ERR_NOT_POSTED;
        bool reported = false;
    };

    template<typename T>
    T *
    controlAddress(const nixl_b_params_t &params, const char *key) {
        const auto it = params.find(key);
        return it == params.end() ? nullptr : reinterpret_cast<T *>(std::stoull(it->second));
    }

    class mockCodec : public nixlBackendEngine, public nixl::detail::StorageCodec {
    public:
        explicit mockCodec(const nixlBackendInitParams *params)
            : nixlBackendEngine(params,
                                nixl_backend_capability_t::LOCAL |
                                    nixl_backend_capability_t::TRANSFORM),
              control_([&]() -> codecControl & {
                  auto *control = controlAddress<codecControl>(*params->customParams, "control");
                  return control ? *control : localControl_;
              }()),
              decodeGate_(controlAddress<uint8_t>(*params->customParams, "decode_gate")) {
            const auto fail_decode = params->customParams->find("fail_decode");
            if (fail_decode != params->customParams->end()) {
                control_.failDecode = std::stoull(fail_decode->second);
            }
            (void)setInitParam("supported_ops", default_supported_ops);
        }

        nixl_mem_list_t
        getSupportedMems() const override {
            if (control_.registerNoMemory) {
                return {};
            }
            return {control_.registerVramOnly ? VRAM_SEG : DRAM_SEG};
        }

        size_t
        storageBlockBytes(nixl_mem_t memory) const noexcept override {
            return memory == DRAM_SEG ? control_.storageBlockBytes : 0;
        }

        std::unique_ptr<nixl::detail::StorageWriteSession>
        openStorageWrite(size_t, nixl::detail::StorageRegistrar) const override {
            return nullptr;
        }

        void
        setStorageWriteParams(size_t, nixl_blob_t &) const override {}

        void
        setStorageReadParams(std::span<const size_t> wire_bytes, nixl_blob_t &params) const override {
            for (const auto size : wire_bytes) {
                params += std::to_string(size) + ",";
            }
        }

        nixl_status_t
        registerMem(const nixlBlobDesc &desc, const nixl_mem_t &, nixlBackendMD *&out) override {
            ++control_.registrationCalls;
            if (control_.rejectRegistration) {
                return NIXL_ERR_NOT_ALLOWED;
            }
            if (desc.len == 256 * 1024 * 1024) {
                control_.payload = desc.addr;
            } else if (desc.len == 4 * 1024 * 1024) {
                control_.headers = desc.addr;
            }
            auto registration = std::make_unique<nixlBackendMD>(true);
            out = registration.release();
            return NIXL_SUCCESS;
        }

        nixl_status_t
        deregisterMem(nixlBackendMD *metadata) override {
            ++control_.deregistrationCalls;
            delete metadata;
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
        loadLocalMD(nixlBackendMD *input, nixlBackendMD *&output) override {
            output = input;
            return NIXL_SUCCESS;
        }

        nixl_status_t
        prepXfer(const nixl_xfer_op_t &op,
                 const nixl_meta_dlist_t &local,
                 const nixl_meta_dlist_t &remote,
                 const std::string &,
                 nixlBackendReqH *&handle,
                 const nixl_opt_b_args_t *opts) const override {
            if (control_.storageBlockBytes && op == NIXL_READ) {
                if (!opts || local.isEmpty() || local.descCount() != remote.descCount() ||
                    local.getType() != DRAM_SEG || remote.getType() != DRAM_SEG) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                std::string expected;
                auto request =
                    std::make_unique<codecRequest>(op, local[0], remote[0], opts->trackFlags);
                for (int i = 0; i < local.descCount(); ++i) {
                    if (local[i].addr != remote[i].addr ||
                        local[i].len != control_.storageBlockBytes ||
                        local[i].len != remote[i].len) {
                        return NIXL_ERR_INVALID_PARAM;
                    }
                    request->aliased.emplace_back(local[i].addr, local[i].len, local[i].devId);
                    expected += "2,";
                }
                if (opts->customParam != expected) {
                    return NIXL_ERR_INVALID_PARAM;
                }
                ++control_.decodePrepares;
                handle = request.release();
                return NIXL_SUCCESS;
            }
            if (local.getType() != DRAM_SEG || remote.getType() != DRAM_SEG ||
                local.descCount() != 1 || remote.descCount() != 1 ||
                local[0].len != remote[0].len || local[0].len < 2 || !opts) {
                return NIXL_ERR_INVALID_PARAM;
            }
            const auto &parameters = opts->customParam;
            const bool valid = !control_.expectedCustomParam.empty() ?
                parameters == control_.expectedCustomParam :
                parameters.empty() || parameters == "data_type=UCHAR\n" ||
                    parameters == "data_type=UCHAR\ncompression_algorithm=ANS\n" ||
                    parameters == "compression_algorithm=ANS\ndata_type=UCHAR\n";
            if (!valid) {
                return NIXL_ERR_INVALID_PARAM;
            }
            if (op == NIXL_READ) {
                ++control_.decodePrepares;
            } else if (++control_.encodePrepares == control_.failEncodePrepare) {
                return NIXL_ERR_BACKEND;
            }
            auto request =
                std::make_unique<codecRequest>(op, local[0], remote[0], opts->trackFlags);
            handle = request.release();
            return NIXL_SUCCESS;
        }

        nixl_status_t
        postXfer(const nixl_xfer_op_t &,
                 const nixl_meta_dlist_t &,
                 const nixl_meta_dlist_t &,
                 const std::string &,
                 nixlBackendReqH *&handle,
                 const nixl_opt_b_args_t *opts) const override {
            if (opts && !opts->customParam.empty()) {
                return NIXL_ERR_INVALID_PARAM;
            }
            auto &request = *static_cast<codecRequest *>(handle);
            request.reported = false;
            request.bytes = 0;
            if (request.op == NIXL_READ) {
                if (activeDecodes_ == control_.decodeLimit) {
                    ++control_.decodeRefusals;
                    return request.status = NIXL_ERR_NOT_ALLOWED;
                }
                request.attempt = ++control_.decodePosts;
                ++activeDecodes_;
                if (!request.aliased.empty()) {
                    control_.decodeBatchSizes.push_back(request.aliased.size());
                }
                return request.status = NIXL_IN_PROG;
            }
            request.attempt = ++control_.encodePosts;
            if (control_.failAllEncodePosts || request.attempt == control_.failEncodePost) {
                *reinterpret_cast<uint8_t *>(request.remote.addr) = 0xed;
                return request.status = NIXL_ERR_BACKEND;
            }
            return request.status = control_.inlineEncode ? progress(request) : NIXL_IN_PROG;
        }

        nixl_status_t
        checkXfer(nixlBackendReqH *handle) const override {
            auto &request = *static_cast<codecRequest *>(handle);
            if (request.status == NIXL_IN_PROG) {
                request.status = progress(request);
            }
            return request.status;
        }

        nixl_status_t
        checkXferEvents(nixlBackendReqH *handle, nixl_xfer_entry_events_t &events) const override {
            auto &request = *static_cast<codecRequest *>(handle);
            if (request.trackFlags == 0) {
                return NIXL_ERR_NOT_SUPPORTED;
            }
            const auto status = checkXfer(handle);
            if (status != NIXL_IN_PROG && status != NIXL_ERR_NOT_POSTED && !request.reported) {
                const auto flag =
                    status == NIXL_SUCCESS ? NIXL_XFER_TRACK_SUCCESSES : NIXL_XFER_TRACK_ERRORS;
                if (request.trackFlags & flag) {
                    nixl_xfer_entry_event_t event{0, status};
                    if (status == NIXL_SUCCESS && request.op == NIXL_WRITE) {
                        event.data = xferEntryEventDataCompression{
                            control_.reportedEncodedBytes.value_or(request.bytes)};
                    }
                    events.push_back(event);
                }
                request.reported = true;
            }
            return status;
        }

        nixl_status_t
        releaseReqH(nixlBackendReqH *handle) const override {
            delete handle;
            return NIXL_SUCCESS;
        }

    private:
        nixl_status_t
        progress(codecRequest &request) const {
            auto *local = reinterpret_cast<uint8_t *>(request.local.addr);
            auto *remote = reinterpret_cast<uint8_t *>(request.remote.addr);
            if (request.op == NIXL_READ) {
                // The caller-driven test uses the byte to hold and observe admitted decode work.
                if (decodeGate_ && *decodeGate_) {
                    *decodeGate_ = 2;
                    return NIXL_IN_PROG;
                }
                if (control_.holdDecode || request.attempt == control_.holdDecodeAttempt) {
                    return NIXL_IN_PROG;
                }
                --activeDecodes_;
                if (request.attempt == control_.failDecode) {
                    ++control_.decodeFailures;
                    local[0] = 0xed;
                    return NIXL_ERR_BACKEND;
                }
                if (!request.aliased.empty()) {
                    for (const auto &block : request.aliased) {
                        auto *data = reinterpret_cast<uint8_t *>(block.addr);
                        if (data[0] != 0xff) {
                            return NIXL_ERR_BACKEND;
                        }
                        std::memset(data, data[1], block.len);
                    }
                    return NIXL_SUCCESS;
                }
                if (remote[0] == 0xff) {
                    std::memset(local, remote[1], request.local.len);
                } else {
                    std::transform(remote, remote + request.local.len, local, [](uint8_t byte) {
                        return byte ^ 0x80;
                    });
                }
                return NIXL_SUCCESS;
            }
            if (request.attempt == control_.holdEncode) {
                return NIXL_IN_PROG;
            }
            if (request.attempt == control_.failEncodePoll) {
                remote[0] = 0xed;
                return NIXL_ERR_NOT_SUPPORTED;
            }
            if (local[0] == 0x31) {
                remote[0] = 0xff;
                remote[1] = local[0];
                request.bytes = 2;
            } else {
                std::transform(local, local + request.local.len, remote, [](uint8_t byte) {
                    return byte ^ 0x80;
                });
                request.bytes = request.local.len;
            }
            return NIXL_SUCCESS;
        }

        codecControl localControl_;
        codecControl &control_;
        uint8_t *const decodeGate_;
        mutable size_t activeDecodes_ = 0;
    };

} // namespace
} // namespace mocks

extern "C" nixlBackendPlugin *
nixl_plugin_init() {
    return nixlBackendPluginCreator<mocks::mockCodec>::create(
        NIXL_PLUGIN_API_VERSION, "MOCK_CODEC", "0.1.0", {}, {DRAM_SEG});
}

extern "C" void
nixl_plugin_fini() {}
