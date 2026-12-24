/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "ucx_thread_engine.h"

#include "common/nixl_log.h"
#include "common/nixl_time.h"
#include "common/scoped_fd.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <vector>
#include <poll.h>
#include <sys/eventfd.h>

#include "ucx_utils.h"

namespace {

class nixlUcxSharedThread final : public nixlUcxThread {
public:
    nixlUcxSharedThread(const nixlUcxEngine *engine,
                        std::vector<nixlUcxWorker *> workers,
                        nixlTime::us_t delay)
        : nixlUcxThread(engine, std::move(workers)),
          controlFd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        if (!controlFd_.valid()) {
            throw std::runtime_error("Failed to create progress thread control eventfd");
        }

        // TODO: We need delay to manual periodic wakeup/polling as a temporary
        // workaround for UCX bug (poll wouldn't wake up some fds in particular
        // circumstances)

        // This will ensure that the resulting delay is at least 1ms and fits into int in order for
        // it to be compatible with poll()
        const int delay_us =
            static_cast<int>(std::clamp<nixlTime::us_t>(delay, 1, std::numeric_limits<int>::max()));
        delay_ = std::chrono::ceil<std::chrono::milliseconds>(std::chrono::microseconds(delay_us));

        pollFds_.reserve(getWorkers().size() + 1);
        for (const auto *worker : getWorkers()) {
            pollFds_.push_back({worker->getEfd(), POLLIN, 0});
        }
        pollFds_.push_back({controlFd_.get(), POLLIN, 0});
        thread_ = startThread();
    }

protected:
    void
    run(std::stop_token token) override {
        NIXL_DEBUG << "shared " << *this << " running";
        // A stop request wakes the poll below through the control eventfd
        const std::stop_callback wake(token, [this]() {
            int ret;
            do {
                ret = eventfd_write(controlFd_.get(), 1);
            } while ((ret < 0) && (errno == EINTR));
            if (ret < 0) {
                NIXL_PERROR << "Failed to write to progress thread control eventfd";
            }
        });

        // Set timeout event so that the main loop would progress all workers on first iteration
        bool timeout = true;
        while (!token.stop_requested()) {
            bool idle = true;
            for (size_t i = 0; i < pollFds_.size() - 1; i++) {
                if (!(pollFds_[i].revents & POLLIN) && !timeout) {
                    continue;
                }
                pollFds_[i].revents = 0;
                nixlUcxWorker *worker = getWorkers()[i];
                if (!worker->progressLoop() || (worker->arm() == NIXL_IN_PROG)) {
                    idle = false;
                }
            }

            // Sleep only once all workers are idle and armed. Until then progress all of them,
            // so that a busy worker holds back neither the others nor a stop request.
            if (!idle) {
                timeout = true;
                continue;
            }
            timeout = false;

            int ret;
            while ((ret = poll(pollFds_.data(), pollFds_.size(), delay_.count())) < 0) {
                NIXL_PTRACE << "Call to poll() was interrupted, retrying";
            }

            if (!ret) {
                timeout = true;
            } else if (pollFds_.back().revents & POLLIN) {
                // The eventfd is signaled only for shutdown, no need to read anything.
                break;
            }
        }

        NIXL_DEBUG << "shared " << *this << " exiting";
    }

private:
    std::chrono::milliseconds delay_;
    const nixl::scopedFd controlFd_;
    std::vector<pollfd> pollFds_;
    std::jthread thread_;
};

} // namespace

nixlUcxThreadEngine::nixlUcxThreadEngine(const nixlBackendInitParams &init_params,
                                         size_t num_dedicated_workers,
                                         std::optional<ucs_memory_type_t> required_device_type)
    : nixlUcxEngine(init_params,
                    num_dedicated_workers,
                    init_params.enableProgTh ? nixl_backend_capability_t::COMPLETION :
                                               nixl_backend_capability_t::NONE,
                    required_device_type) {
    if (!init_params.enableProgTh) {
        return;
    }

    if (!nixlUcxMtLevelIsSupported(nixl::ucx::mt_mode_t::WORKER)) {
        throw std::invalid_argument("UCX library does not support multi-threading");
    }

    std::vector<nixlUcxWorker *> workers;
    workers.reserve(getSharedWorkers().size());
    for (const auto &worker : getSharedWorkers()) {
        workers.push_back(worker.get());
    }
    thread_ =
        std::make_unique<nixlUcxSharedThread>(this, std::move(workers), init_params.pthrDelay);
}

void
nixlUcxThreadEngine::appendNotif(std::string &&remote_name, std::string &&msg) {
    const std::lock_guard lock(notifMutex_);
    notifList_.emplace_back(std::move(remote_name), std::move(msg));
}

nixl_status_t
nixlUcxThreadEngine::getNotifs(notif_list_t &notif_list) {
    if (!notif_list.empty()) {
        return NIXL_ERR_INVALID_PARAM;
    }

    if (!thread_) {
        progressLoop();
    }

    const std::lock_guard lock(notifMutex_);
    notifList_.swap(notif_list);
    return NIXL_SUCCESS;
}
