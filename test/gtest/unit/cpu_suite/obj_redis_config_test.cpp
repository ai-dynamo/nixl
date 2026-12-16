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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common.h"
#include "nixl_descriptors.h"
#include "nixl_types.h"
#include "object/engine_utils.h"
#include "object/rdma/rdma_protocol.h"

#ifdef HAVE_NIXL_OBJ_UTILS
#include "object/s3/aws_sdk_init.h"
#include "object/s3/utils.h"
#endif

#ifdef HAVE_NIXL_REDIS_BACKEND
#include "redis_backend.h"
#include "redis_client.h"
#endif

namespace gtest {
namespace cpu_suite {

    namespace {

        // ---------------------------------------------------------------------
        // Always-built pure-CPU tests for src/utils/object/engine_utils.h
        // and src/utils/object/rdma/rdma_protocol.h (zero AWS SDK dependency).
        // ---------------------------------------------------------------------

        TEST(ObjEngineUtilsTest, GetNumThreadsDefaultsAndOverrides) {
            const std::size_t expected_default =
                std::max(1u, std::thread::hardware_concurrency() / 2);

            EXPECT_EQ(getNumThreads(nullptr), expected_default);

            const nixl_b_params_t empty_params;
            EXPECT_EQ(getNumThreads(&empty_params), expected_default);

            const nixl_b_params_t one_thread = {{"num_threads", "1"}};
            EXPECT_EQ(getNumThreads(&one_thread), 1u);

            const nixl_b_params_t sixteen_threads = {{"num_threads", "16"}};
            EXPECT_EQ(getNumThreads(&sixteen_threads), 16u);
        }

        TEST(ObjEngineUtilsTest, GetNumThreadsRejectsInvalidValues) {
            const nixl_b_params_t non_numeric = {{"num_threads", "abc"}};
            EXPECT_THROW((void)getNumThreads(&non_numeric), std::runtime_error);

            const nixl_b_params_t negative = {{"num_threads", "-4"}};
            EXPECT_THROW((void)getNumThreads(&negative), std::runtime_error);

            const nixl_b_params_t trailing_junk = {{"num_threads", "8threads"}};
            EXPECT_THROW((void)getNumThreads(&trailing_junk), std::runtime_error);

            const nixl_b_params_t empty_str = {{"num_threads", ""}};
            EXPECT_THROW((void)getNumThreads(&empty_str), std::runtime_error);
        }

        TEST(ObjEngineUtilsTest, GetCrtMinLimitDefaultsDecimalHexAndErrors) {
            EXPECT_EQ(getCrtMinLimit(nullptr), 0u);

            const nixl_b_params_t empty_params;
            EXPECT_EQ(getCrtMinLimit(&empty_params), 0u);

            const nixl_b_params_t zero_limit = {{"crtMinLimit", "0"}};
            EXPECT_EQ(getCrtMinLimit(&zero_limit), 0u);

            const nixl_b_params_t five_mib = {{"crtMinLimit", "5242880"}};
            EXPECT_EQ(getCrtMinLimit(&five_mib), 5242880u);

            const nixl_b_params_t hex_limit = {{"crtMinLimit", "0x100000"}};
            EXPECT_EQ(getCrtMinLimit(&hex_limit), 1048576u);

            const nixl_b_params_t negative = {{"crtMinLimit", "-1"}};
            EXPECT_THROW((void)getCrtMinLimit(&negative), std::runtime_error);

            const nixl_b_params_t suffixed = {{"crtMinLimit", "5MiB"}};
            EXPECT_THROW((void)getCrtMinLimit(&suffixed), std::runtime_error);
        }

        TEST(ObjEngineUtilsTest, AcceleratedAndEngineTypeSelection) {
            EXPECT_STREQ(default_accel_engine_type, "s3");
            EXPECT_FALSE(isAcceleratedRequested(nullptr));
            EXPECT_EQ(getAccelType(nullptr), "");
            EXPECT_FALSE(isGenericAccelRequested(nullptr));

            for (const char *truthy : {"true", "TRUE", "1", "yes", "y", "on", "enable"}) {
                const nixl_b_params_t params = {{"accelerated", truthy}};
                EXPECT_TRUE(isAcceleratedRequested(&params)) << "Token: " << truthy;
                EXPECT_TRUE(isGenericAccelRequested(&params)) << "Token: " << truthy;
            }

            for (const char *falsy : {"false", "FALSE", "0", "no", "n", "off", "disable"}) {
                const nixl_b_params_t params = {{"accelerated", falsy}, {"type", "s3"}};
                EXPECT_FALSE(isAcceleratedRequested(&params)) << "Token: " << falsy;
                EXPECT_FALSE(isGenericAccelRequested(&params)) << "Token: " << falsy;
            }

            const nixl_b_params_t explicit_s3 = {{"accelerated", "true"}, {"type", "s3"}};
            EXPECT_EQ(getAccelType(&explicit_s3), "s3");
            EXPECT_TRUE(isGenericAccelRequested(&explicit_s3));

            const nixl_b_params_t empty_type = {{"accelerated", "true"}, {"type", ""}};
            EXPECT_EQ(getAccelType(&empty_type), "");
            EXPECT_TRUE(isGenericAccelRequested(&empty_type));

            const nixl_b_params_t vendor_type = {{"accelerated", "true"}, {"type", "dell"}};
            EXPECT_EQ(getAccelType(&vendor_type), "dell");
            EXPECT_FALSE(isGenericAccelRequested(&vendor_type));

            // Engine type matching is exact/case-sensitive.
            const nixl_b_params_t uppercase_s3 = {{"accelerated", "true"}, {"type", "S3"}};
            EXPECT_FALSE(isGenericAccelRequested(&uppercase_s3));

            const nixl_b_params_t bad_bool = {{"accelerated", "maybe"}};
            EXPECT_THROW((void)isAcceleratedRequested(&bad_bool), std::runtime_error);
            EXPECT_THROW((void)isGenericAccelRequested(&bad_bool), std::runtime_error);
        }

        TEST(ObjRdmaProtocolBoundaryTest, HttpBoundariesOverflowAndTimeoutInvariants) {
            using namespace nixl_obj_rdma;

            EXPECT_EQ(parseRdmaReply("100"), 100);
            EXPECT_EQ(parseRdmaReply("403"), 403);
            EXPECT_EQ(parseRdmaReply("404"), 404);
            EXPECT_EQ(parseRdmaReply("500"), 500);
            EXPECT_EQ(parseRdmaReply("503"), 503);
            EXPECT_EQ(parseRdmaReply("599"), 599);

            EXPECT_EQ(parseRdmaReply("0"), 0);
            EXPECT_EQ(parseRdmaReply("-0"), 0);
            EXPECT_EQ(parseRdmaReply("-501"), 0);
            EXPECT_EQ(parseRdmaReply("99999999999999999999"), 0);

            EXPECT_EQ(rdma_max_attempts, 2);
            EXPECT_EQ(rdma_connect_timeout_secs, 5L);
            EXPECT_EQ(rdma_timeout_secs, 10L);
            EXPECT_LT(rdma_connect_timeout_secs, rdma_timeout_secs);
        }

#ifdef HAVE_NIXL_OBJ_UTILS
        // ---------------------------------------------------------------------
        // S3 utility tests (compiled only when obj_utils_interface / AWS SDK
        // is present so minimal CPU builds stay dependency-free).
        // ---------------------------------------------------------------------

        struct fakeChecksumConfig {
            Aws::Client::RequestChecksumCalculation requestChecksumCalculation =
                Aws::Client::RequestChecksumCalculation::WHEN_SUPPORTED;
            Aws::Client::ResponseChecksumValidation responseChecksumValidation =
                Aws::Client::ResponseChecksumValidation::WHEN_SUPPORTED;
        };

        struct fakeS3ClientConfig {
            std::string endpointOverride;
            Aws::Http::Scheme scheme = Aws::Http::Scheme::HTTPS;
            std::string region;
            fakeChecksumConfig checksumConfig;
            std::string caFile;
        };

        TEST(ObjS3UtilsTest, CreateAWSCredentialsCombinations) {
            nixl_s3_utils::initAWSSDK();

            EXPECT_FALSE(nixl_s3_utils::createAWSCredentials(nullptr).has_value());

            const nixl_b_params_t empty;
            EXPECT_FALSE(nixl_s3_utils::createAWSCredentials(&empty).has_value());

            const nixl_b_params_t only_access = {{"access_key", "AKIAEXAMPLE"}};
            EXPECT_FALSE(nixl_s3_utils::createAWSCredentials(&only_access).has_value());

            const nixl_b_params_t only_secret = {{"secret_key", "SECRETEXAMPLE"}};
            EXPECT_FALSE(nixl_s3_utils::createAWSCredentials(&only_secret).has_value());

            const nixl_b_params_t empty_secret = {
                {"access_key", "AKIAEXAMPLE"},
                {"secret_key", ""},
            };
            EXPECT_FALSE(nixl_s3_utils::createAWSCredentials(&empty_secret).has_value());

            const nixl_b_params_t basic_creds = {
                {"access_key", "AKIAEXAMPLE"},
                {"secret_key", "SECRETEXAMPLE"},
            };
            const auto creds = nixl_s3_utils::createAWSCredentials(&basic_creds);
            ASSERT_TRUE(creds.has_value());
            EXPECT_EQ(creds->GetAWSAccessKeyId(), "AKIAEXAMPLE");
            EXPECT_EQ(creds->GetAWSSecretKey(), "SECRETEXAMPLE");
            EXPECT_TRUE(creds->GetSessionToken().empty());

            const nixl_b_params_t session_creds = {
                {"access_key", "AKIAEXAMPLE"},
                {"secret_key", "SECRETEXAMPLE"},
                {"session_token", "TOKEN123"},
            };
            const auto full_creds = nixl_s3_utils::createAWSCredentials(&session_creds);
            ASSERT_TRUE(full_creds.has_value());
            EXPECT_EQ(full_creds->GetAWSAccessKeyId(), "AKIAEXAMPLE");
            EXPECT_EQ(full_creds->GetAWSSecretKey(), "SECRETEXAMPLE");
            EXPECT_EQ(full_creds->GetSessionToken(), "TOKEN123");
        }

        TEST(ObjS3UtilsTest, GetUseVirtualAddressingParsing) {
            EXPECT_FALSE(nixl_s3_utils::getUseVirtualAddressing(nullptr));

            const nixl_b_params_t empty;
            EXPECT_FALSE(nixl_s3_utils::getUseVirtualAddressing(&empty));

            const nixl_b_params_t enabled = {{"use_virtual_addressing", "true"}};
            EXPECT_TRUE(nixl_s3_utils::getUseVirtualAddressing(&enabled));

            const nixl_b_params_t enabled_yes = {{"use_virtual_addressing", "yes"}};
            EXPECT_TRUE(nixl_s3_utils::getUseVirtualAddressing(&enabled_yes));

            const nixl_b_params_t disabled = {{"use_virtual_addressing", "0"}};
            EXPECT_FALSE(nixl_s3_utils::getUseVirtualAddressing(&disabled));

            const nixl_b_params_t invalid = {{"use_virtual_addressing", "not-a-bool"}};
            EXPECT_THROW((void)nixl_s3_utils::getUseVirtualAddressing(&invalid),
                         std::runtime_error);
        }

        TEST(ObjS3UtilsTest, GetBucketNameParamAndEnvFallback) {
            ScopedEnv env;
            env.unsetVar("AWS_DEFAULT_BUCKET");

            const nixl_b_params_t empty;
            EXPECT_THROW((void)nixl_s3_utils::getBucketName(nullptr), std::runtime_error);
            EXPECT_THROW((void)nixl_s3_utils::getBucketName(&empty), std::runtime_error);

            env.addVar("AWS_DEFAULT_BUCKET", "env-bucket");
            EXPECT_EQ(nixl_s3_utils::getBucketName(nullptr), "env-bucket");
            EXPECT_EQ(nixl_s3_utils::getBucketName(&empty), "env-bucket");

            const nixl_b_params_t blank_param = {{"bucket", ""}};
            EXPECT_EQ(nixl_s3_utils::getBucketName(&blank_param), "env-bucket");

            const nixl_b_params_t explicit_param = {{"bucket", "param-bucket"}};
            EXPECT_EQ(nixl_s3_utils::getBucketName(&explicit_param), "param-bucket");

            env.addVar("AWS_DEFAULT_BUCKET", "");
            EXPECT_THROW((void)nixl_s3_utils::getBucketName(&empty), std::runtime_error);
        }

        TEST(ObjS3UtilsTest, ConfigureClientCommonPopulatesFieldsAndValidates) {
            fakeS3ClientConfig untouched;
            nixl_s3_utils::configureClientCommon(untouched, nullptr);
            EXPECT_TRUE(untouched.endpointOverride.empty());
            EXPECT_EQ(untouched.scheme, Aws::Http::Scheme::HTTPS);
            EXPECT_TRUE(untouched.region.empty());
            EXPECT_TRUE(untouched.caFile.empty());

            const nixl_b_params_t all_http = {
                {"endpoint_override", "http://127.0.0.1:9000"},
                {"scheme", "http"},
                {"region", "us-west-2"},
                {"req_checksum", "required"},
                {"resp_checksum", "required"},
                {"ca_bundle", "/etc/ssl/certs/ca-certificates.crt"},
            };
            fakeS3ClientConfig http_cfg;
            nixl_s3_utils::configureClientCommon(http_cfg, &all_http);
            EXPECT_EQ(http_cfg.endpointOverride, "http://127.0.0.1:9000");
            EXPECT_EQ(http_cfg.scheme, Aws::Http::Scheme::HTTP);
            EXPECT_EQ(http_cfg.region, "us-west-2");
            EXPECT_EQ(http_cfg.checksumConfig.requestChecksumCalculation,
                      Aws::Client::RequestChecksumCalculation::WHEN_REQUIRED);
            EXPECT_EQ(http_cfg.checksumConfig.responseChecksumValidation,
                      Aws::Client::ResponseChecksumValidation::WHEN_REQUIRED);
            EXPECT_EQ(http_cfg.caFile, "/etc/ssl/certs/ca-certificates.crt");

            const nixl_b_params_t all_https = {
                {"scheme", "https"},
                {"req_checksum", "supported"},
                {"resp_checksum", "supported"},
            };
            fakeS3ClientConfig https_cfg;
            https_cfg.scheme = Aws::Http::Scheme::HTTP;
            https_cfg.checksumConfig.requestChecksumCalculation =
                Aws::Client::RequestChecksumCalculation::WHEN_REQUIRED;
            https_cfg.checksumConfig.responseChecksumValidation =
                Aws::Client::ResponseChecksumValidation::WHEN_REQUIRED;
            nixl_s3_utils::configureClientCommon(https_cfg, &all_https);
            EXPECT_EQ(https_cfg.scheme, Aws::Http::Scheme::HTTPS);
            EXPECT_EQ(https_cfg.checksumConfig.requestChecksumCalculation,
                      Aws::Client::RequestChecksumCalculation::WHEN_SUPPORTED);
            EXPECT_EQ(https_cfg.checksumConfig.responseChecksumValidation,
                      Aws::Client::ResponseChecksumValidation::WHEN_SUPPORTED);

            const nixl_b_params_t bad_scheme = {{"scheme", "ftp"}};
            EXPECT_THROW(nixl_s3_utils::configureClientCommon(https_cfg, &bad_scheme),
                         std::runtime_error);

            const nixl_b_params_t bad_req_checksum = {{"req_checksum", "always"}};
            EXPECT_THROW(nixl_s3_utils::configureClientCommon(https_cfg, &bad_req_checksum),
                         std::runtime_error);

            const nixl_b_params_t bad_resp_checksum = {{"resp_checksum", "never"}};
            EXPECT_THROW(nixl_s3_utils::configureClientCommon(https_cfg, &bad_resp_checksum),
                         std::runtime_error);
        }
#endif // HAVE_NIXL_OBJ_UTILS

#ifdef HAVE_NIXL_REDIS_BACKEND
        // ---------------------------------------------------------------------
        // Pure-CPU Redis config and engine error-path tests (no redis-server
        // needed). Suite names deliberately avoid the "redis*" prefix so they
        // execute inside unit_cpu_fast (--gtest_filter=-redis*:redisPool*).
        // ---------------------------------------------------------------------

        void
        clearRedisEnv(ScopedEnv &env) {
            env.unsetVar("REDIS_HOST");
            env.unsetVar("REDIS_PORT");
            env.unsetVar("REDIS_USERNAME");
            env.unsetVar("REDIS_PASSWORD");
            env.unsetVar("REDIS_DB");
            env.unsetVar("REDIS_POOL_SIZE");
        }

        TEST(ObjRedisConfigTest, NullParamsUsesDefaultsAndReadsEnvironment) {
            ScopedEnv env;
            clearRedisEnv(env);

            const auto defaults = RedisConfig::fromBackendParams(nullptr);
            EXPECT_EQ(defaults.host, "localhost");
            EXPECT_EQ(defaults.port, 6379);
            EXPECT_TRUE(defaults.username.empty());
            EXPECT_TRUE(defaults.password.empty());
            EXPECT_EQ(defaults.db, 0);
            EXPECT_EQ(defaults.pool_size, 8);

            env.addVar("REDIS_HOST", "10.0.0.5");
            env.addVar("REDIS_PORT", "6389");
            env.addVar("REDIS_USERNAME", "svc-user");
            env.addVar("REDIS_PASSWORD", "svc-pass");
            env.addVar("REDIS_DB", "4");
            env.addVar("REDIS_POOL_SIZE", "12");

            const auto from_env = RedisConfig::fromBackendParams(nullptr);
            EXPECT_EQ(from_env.host, "10.0.0.5");
            EXPECT_EQ(from_env.port, 6389);
            EXPECT_EQ(from_env.username, "svc-user");
            EXPECT_EQ(from_env.password, "svc-pass");
            EXPECT_EQ(from_env.db, 4);
            EXPECT_EQ(from_env.pool_size, 12);
        }

        TEST(ObjRedisConfigTest, PortBoundariesAndInvalidPortErrors) {
            ScopedEnv env;
            clearRedisEnv(env);

            const nixl_b_params_t min_port = {{"port", "1"}};
            EXPECT_EQ(RedisConfig::fromBackendParams(&min_port).port, 1);

            const nixl_b_params_t max_port = {{"port", "65535"}};
            EXPECT_EQ(RedisConfig::fromBackendParams(&max_port).port, 65535);

            const nixl_b_params_t zero_port = {{"port", "0"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&zero_port), std::invalid_argument);

            const nixl_b_params_t negative_port = {{"port", "-1"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&negative_port),
                         std::invalid_argument);

            const nixl_b_params_t overflow_port = {{"port", "65536"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&overflow_port),
                         std::invalid_argument);

            const nixl_b_params_t bad_port = {{"port", "not-a-port"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&bad_port), std::runtime_error);

            const nixl_b_params_t trailing_port = {{"port", "6379x"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&trailing_port), std::runtime_error);

            // Out-of-range env port throws when no explicit param overrides it,
            // and is superseded when a valid backend param is provided.
            env.addVar("REDIS_PORT", "70000");
            EXPECT_THROW((void)RedisConfig::fromBackendParams(nullptr), std::invalid_argument);
            EXPECT_EQ(RedisConfig::fromBackendParams(&min_port).port, 1);
        }

        TEST(ObjRedisConfigTest, AuthDbAndPoolSizeEdgeCases) {
            ScopedEnv env;
            clearRedisEnv(env);

            // Legacy Redis AUTH allows password without username.
            const nixl_b_params_t pass_only = {{"password", "secret"}};
            const auto pass_cfg = RedisConfig::fromBackendParams(&pass_only);
            EXPECT_TRUE(pass_cfg.username.empty());
            EXPECT_EQ(pass_cfg.password, "secret");

            // Username from env without password fails; adding password param succeeds.
            env.addVar("REDIS_USERNAME", "env-acl");
            EXPECT_THROW((void)RedisConfig::fromBackendParams(nullptr), std::invalid_argument);
            const auto mixed_cfg = RedisConfig::fromBackendParams(&pass_only);
            EXPECT_EQ(mixed_cfg.username, "env-acl");
            EXPECT_EQ(mixed_cfg.password, "secret");

            // Minimum valid db=0 and pool_size=1; negative pool_size and invalid env vars throw.
            clearRedisEnv(env);
            const nixl_b_params_t min_valid = {{"db", "0"}, {"pool_size", "1"}};
            const auto min_cfg = RedisConfig::fromBackendParams(&min_valid);
            EXPECT_EQ(min_cfg.db, 0);
            EXPECT_EQ(min_cfg.pool_size, 1);

            const nixl_b_params_t neg_pool = {{"pool_size", "-3"}};
            EXPECT_THROW((void)RedisConfig::fromBackendParams(&neg_pool), std::invalid_argument);

            env.addVar("REDIS_DB", "-2");
            EXPECT_THROW((void)RedisConfig::fromBackendParams(nullptr), std::invalid_argument);

            env.addVar("REDIS_DB", "bad");
            EXPECT_THROW((void)RedisConfig::fromBackendParams(nullptr), std::runtime_error);

            clearRedisEnv(env);
            env.addVar("REDIS_POOL_SIZE", "0");
            EXPECT_THROW((void)RedisConfig::fromBackendParams(nullptr), std::invalid_argument);
        }

        TEST(ObjRedisConfigTest, EnginePureCpuErrorPathsWithoutRedisDaemon) {
            nixl_b_params_t custom_params;
            nixlBackendInitParams init_params;
            init_params.localAgent = "cpu_suite_redis_agent";
            init_params.type = REDIS_PLUGIN_NAME;
            init_params.customParams = &custom_params;
            init_params.enableProgTh = false;
            init_params.pthrDelay = 0;
            init_params.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;

            // Construct with null iRedisClient to verify pure-CPU guard paths without a daemon.
            nixlRedisKVEngine engine(&init_params, nullptr);

            const auto mems = engine.getSupportedMems();
            EXPECT_EQ(mems.size(), 2u);
            EXPECT_NE(std::find(mems.begin(), mems.end(), OBJ_SEG), mems.end());
            EXPECT_NE(std::find(mems.begin(), mems.end(), DRAM_SEG), mems.end());

            EXPECT_EQ(engine.connect("peer"), NIXL_SUCCESS);
            EXPECT_EQ(engine.disconnect("peer"), NIXL_SUCCESS);
            EXPECT_EQ(engine.unloadMD(nullptr), NIXL_SUCCESS);
            EXPECT_EQ(engine.deregisterMem(nullptr), NIXL_SUCCESS);
            EXPECT_EQ(engine.releaseReqH(nullptr), NIXL_SUCCESS);

            nixlBackendMD *loaded = reinterpret_cast<nixlBackendMD *>(0x1);
            EXPECT_EQ(engine.loadLocalMD(nullptr, loaded), NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(loaded, nullptr);

            for (nixl_mem_t unsupported : {FILE_SEG, VRAM_SEG, BLK_SEG}) {
                nixlBackendMD *out = reinterpret_cast<nixlBackendMD *>(0x1);
                EXPECT_EQ(engine.registerMem(nixlBlobDesc(0, 64, 0, "k"), unsupported, out),
                          NIXL_ERR_NOT_SUPPORTED);
                EXPECT_EQ(out, nullptr);
            }

            nixlBackendMD *empty_key_md = nullptr;
            EXPECT_EQ(engine.registerMem(nixlBlobDesc(0, 64, 0, ""), OBJ_SEG, empty_key_md),
                      NIXL_ERR_INVALID_PARAM);
            EXPECT_EQ(empty_key_md, nullptr);

            nixlBackendMD *valid_md = nullptr;
            ASSERT_EQ(engine.registerMem(nixlBlobDesc(0, 64, 0, "key1"), OBJ_SEG, valid_md),
                      NIXL_SUCCESS);
            ASSERT_NE(valid_md, nullptr);
            EXPECT_EQ(engine.loadLocalMD(valid_md, loaded), NIXL_SUCCESS);
            EXPECT_EQ(loaded, valid_md);

            // queryMem and postXfer fail cleanly with NIXL_ERR_BACKEND when client is null.
            nixl_reg_dlist_t query_descs(OBJ_SEG);
            query_descs.addDesc(nixlBlobDesc(0, 64, 0, "key1"));
            std::vector<nixl_query_resp_t> query_resp;
            EXPECT_EQ(engine.queryMem(query_descs, query_resp), NIXL_ERR_BACKEND);

            nixl_meta_dlist_t local_descs(DRAM_SEG);
            nixl_meta_dlist_t remote_descs(OBJ_SEG);
            local_descs.addDesc(nixlMetaDesc(0x1000, 64, 0));
            remote_descs.addDesc(nixlMetaDesc(0, 64, 0, valid_md));
            nixlBackendReqH *req_h = nullptr;
            ASSERT_EQ(engine.prepXfer(
                          NIXL_WRITE, local_descs, remote_descs, init_params.localAgent, req_h),
                      NIXL_SUCCESS);
            ASSERT_NE(req_h, nullptr);
            EXPECT_EQ(engine.postXfer(
                          NIXL_WRITE, local_descs, remote_descs, init_params.localAgent, req_h),
                      NIXL_ERR_BACKEND);
            EXPECT_EQ(engine.releaseReqH(req_h), NIXL_SUCCESS);
            EXPECT_EQ(engine.deregisterMem(valid_md), NIXL_SUCCESS);
        }
#endif // HAVE_NIXL_REDIS_BACKEND

    } // namespace

} // namespace cpu_suite
} // namespace gtest
