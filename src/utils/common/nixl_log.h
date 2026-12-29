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
#ifndef __NIXL_LOG_H
#define __NIXL_LOG_H

#include <string>
#include <system_error>
#include "absl/log/absl_log.h"
#include "absl/log/absl_check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"

/*-----------------------------------------------------------------------------*
 * Logging Macros (Abseil Stream-style)
 *-----------------------------------------------------------------------------*
 * Ordered by severity (highest to lowest)
 * Usage: NIXL_INFO << "Message part 1 " << variable << " message part 2";
 */

/*
 * Logs a message and terminates the program unconditionally.
 * Maps to Abseil LOG(FATAL). Use for unrecoverable errors.
 */
#define NIXL_FATAL ABSL_LOG(FATAL)

/*
 * Like NIXL_FATAL, but also prints the errno message.
 */
#define NIXL_PFATAL NIXL_FATAL.WithPerror()

/* Logs messages unconditionally (maps to Abseil ERROR level) */
#define NIXL_ERROR ABSL_LOG(ERROR)

/*
 * Like NIXL_ERROR, but also prints the errno message.
 */
#define NIXL_PERROR NIXL_ERROR.WithPerror()

/*
 * Like NIXL_ERROR, but prefixed with current function name and a colon
 */
#define NIXL_ERROR_FUNC NIXL_ERROR << __FUNCTION__ << ": "

/*
 * Logs messages unconditionally (maps to Abseil WARNING level)
 */
#define NIXL_WARN ABSL_LOG(WARNING)

/*
 * Like NIXL_WARN, but also prints the errno message.
 */
#define NIXL_PWARN NIXL_WARN.WithPerror()

/*
 * Logs messages unconditionally (maps to Abseil INFO level)
 */
#define NIXL_INFO ABSL_LOG(INFO)

/*
 * Like NIXL_INFO, but also prints the errno message.
 */
#define NIXL_PINFO NIXL_INFO.WithPerror()

/*
 * Logs messages unconditionally (maps to Abseil verbosity level 1)
 */
#define NIXL_DEBUG ABSL_VLOG(1)

/*
 * Like NIXL_DEBUG, but also prints the errno message.
 */
#define NIXL_PDEBUG NIXL_DEBUG.WithPerror()

/*
 * Logs messages unconditionally (maps to Abseil verbosity level 2)
 * Stripped from release buids.
 */
#define NIXL_TRACE ABSL_DVLOG(2)

/*
 * Like NIXL_TRACE, but also prints the errno message.
 */
#define NIXL_PTRACE NIXL_TRACE.WithPerror()

/*-----------------------------------------------------------------------------*
 * Assertion Macros
 *-----------------------------------------------------------------------------*/

/*
 * Check condition in all builds (debug and release). For critical invariants.
 * Terminates program if condition is false.
 * Allows streaming additional context:
 *      NIXL_ASSERT_ALWAYS(size > 0) << "Size must be positive, got " << size;
 */
#define NIXL_ASSERT_ALWAYS(condition) ABSL_CHECK(condition)

/*
 * Check condition in debug builds only. Used for heavier checks.
 * Terminates program if condition is false.
 * Allows streaming additional context:
 *      NIXL_ASSERT(ptr != nullptr) << "Pointer must not be null";
 */
#define NIXL_ASSERT(condition) ABSL_DCHECK(condition)

/*-----------------------------------------------------------------------------*
 * Helper Functions
 *-----------------------------------------------------------------------------*/

/*
 * Get the error message for the given error number. Thread-safe.
 * @param err: The error number.
 * @return: The error message.
 */
static inline std::string nixl_strerror(int err) {
    return std::error_code(err, std::generic_category()).message();
}

namespace nixl {

/**
 * @enum  log_level_t
 * @brief The levels of NIXL_LOG_LEVEL, most severe first
 */
enum class log_level_t { FATAL, ERROR, WARN, INFO, DEBUG, TRACE };

/**
 * @brief Whether the NIXL macro for @p level logs its records.
 */
[[nodiscard]] static inline bool
isLogLevelEnabled(log_level_t level) {
    switch (level) {
    case log_level_t::FATAL:
        return absl::MinLogLevel() <= absl::LogSeverityAtLeast::kFatal;
    case log_level_t::ERROR:
        return absl::MinLogLevel() <= absl::LogSeverityAtLeast::kError;
    case log_level_t::WARN:
        return absl::MinLogLevel() <= absl::LogSeverityAtLeast::kWarning;
    case log_level_t::INFO:
        return absl::MinLogLevel() <= absl::LogSeverityAtLeast::kInfo;
    case log_level_t::DEBUG:
        return ABSL_VLOG_IS_ON(1);
    case log_level_t::TRACE:
#ifdef NDEBUG
        return false;
#else
        return ABSL_VLOG_IS_ON(2);
#endif
    }
    return false;
}

/**
 * @brief Mirrors records into NIXL_LOG_FILE as well as stderr. Unset or empty
 *        registers no sink, and the file is appended to. Call shutdownLogFile()
 *        before changing the path. A setup failure returns false unless
 *        NIXL_LOG_FILE_ERROR_IS_FATAL is set.
 * @return true when a sink is registered.
 */
bool
initLogFile();

/**
 * @brief Unregisters and destroys the NIXL_LOG_FILE sink. Idempotent.
 *
 * Runs at library unload, which on glibc is after static destructors, so late
 * records still reach the file. That ordering is loader behaviour.
 */
void
shutdownLogFile();

} // namespace nixl

#endif /* __NIXL_LOG_H */
