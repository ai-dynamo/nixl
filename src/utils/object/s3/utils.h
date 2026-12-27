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

#ifndef NIXL_SRC_UTILS_OBJECT_S3_UTILS_H
#define NIXL_SRC_UTILS_OBJECT_S3_UTILS_H

#include <optional>
#include <string>
#include <cstdlib>
#include <aws/core/http/Scheme.h>
#include <aws/core/auth/AWSCredentials.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/utils/memory/stl/AWSStreamFwd.h>
#include "nixl_types.h"
#include "common/backend.h"

namespace nixl_s3_utils {

/**
 * Create AWS credentials from custom parameters.
 * Returns nullopt if access_key or secret_key are not provided.
 */
std::optional<Aws::Auth::AWSCredentials>
createAWSCredentials(const nixl_b_params_t *custom_params);

/**
 * Get use_virtual_addressing setting from custom parameters.
 * Defaults to false if not specified.
 */
bool
getUseVirtualAddressing(const nixl_b_params_t *custom_params);

/**
 * Get bucket name from custom parameters or AWS_DEFAULT_BUCKET env var.
 * Throws runtime_error if bucket cannot be determined.
 */
std::string
getBucketName(const nixl_b_params_t *custom_params);

/**
 * Check that a successful GetObject wrote all @p expected_len bytes into its response
 * stream. S3 answers a range that runs past the end of the object with a shorter body
 * and a success status, which leaves the tail of the destination untouched.
 */
bool
isReadComplete(Aws::IOStream &body, size_t expected_len);

/**
 * Template function to configure common client settings.
 * Works with both Aws::Client::ClientConfiguration and
 * Aws::S3Crt::ClientConfiguration.
 *
 * Supported keys in @p custom_params:
 *  - endpoint_override  S3 endpoint URL
 *  - scheme             "http" or "https"
 *  - region             AWS region string
 *  - req_checksum       Request checksum calculation policy
 *                       ("required" | "supported")
 *  - resp_checksum      Response checksum validation policy
 *                       ("required" | "supported")
 *  - ca_bundle          Path to a CA certificate bundle
 *
 * @param config       Client configuration to populate.
 * @param custom_params  Key-value map; may be nullptr.
 */
template<typename ConfigType>
void
configureClientCommon(ConfigType &config, const nixl_b_params_t *custom_params) {
    if (const auto opt =
            nixl::getBackendParamOptional<std::string>(custom_params, "endpoint_override")) {
        config.endpointOverride = *opt;
    }

    if (const auto opt = nixl::getBackendParamOptional<std::string>(custom_params, "scheme")) {
        if (*opt == "http") {
            config.scheme = Aws::Http::Scheme::HTTP;
        } else if (*opt == "https") {
            config.scheme = Aws::Http::Scheme::HTTPS;
        } else {
            throw std::runtime_error("Invalid scheme: " + *opt);
        }
    }

    if (const auto opt = nixl::getBackendParamOptional<std::string>(custom_params, "region")) {
        config.region = *opt;
    }

    if (const auto opt =
            nixl::getBackendParamOptional<std::string>(custom_params, "req_checksum")) {
        if (*opt == "required") {
            config.checksumConfig.requestChecksumCalculation =
                Aws::Client::RequestChecksumCalculation::WHEN_REQUIRED;
        } else if (*opt == "supported") {
            config.checksumConfig.requestChecksumCalculation =
                Aws::Client::RequestChecksumCalculation::WHEN_SUPPORTED;
        } else {
            throw std::runtime_error("Invalid value for req_checksum: '" + *opt +
                                     "'. Must be 'required' or 'supported'");
        }
    }

    if (const auto opt =
            nixl::getBackendParamOptional<std::string>(custom_params, "resp_checksum")) {
        if (*opt == "required") {
            config.checksumConfig.responseChecksumValidation =
                Aws::Client::ResponseChecksumValidation::WHEN_REQUIRED;
        } else if (*opt == "supported") {
            config.checksumConfig.responseChecksumValidation =
                Aws::Client::ResponseChecksumValidation::WHEN_SUPPORTED;
        } else {
            throw std::runtime_error("Invalid value for resp_checksum: '" + *opt +
                                     "'. Must be 'required' or 'supported'");
        }
    }

    if (const auto opt = nixl::getBackendParamOptional<std::string>(custom_params, "ca_bundle")) {
        config.caFile = *opt;
    }
}

} // namespace nixl_s3_utils

#endif
