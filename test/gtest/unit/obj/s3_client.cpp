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
#include <gtest/gtest.h>

#include <asio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "common.h"
#include "s3/client.h"
#include "s3_crt/client.h"

namespace gtest::obj {
namespace {

    // Minimal S3 endpoint: serves ranged GETs of one object the way S3 does, i.e. a range
    // that runs past the end of the object succeeds with a shorter body.
    class rangeServer {
    public:
        explicit rangeServer(std::string object)
            : object_(std::move(object)),
              acceptor_(io_, asio::ip::tcp::endpoint(asio::ip::address_v4::loopback(), 0)) {
            accept();
            thread_ = std::thread([this] { io_.run(); });
        }

        ~rangeServer() {
            io_.stop();
            thread_.join();
        }

        [[nodiscard]] std::string
        endpoint() const {
            return "127.0.0.1:" + std::to_string(acceptor_.local_endpoint().port());
        }

    private:
        struct session {
            explicit session(asio::ip::tcp::socket s) : socket(std::move(s)) {}

            asio::ip::tcp::socket socket;
            std::string request;
            std::string response;
        };

        void
        accept() {
            acceptor_.async_accept([this](const asio::error_code &ec, asio::ip::tcp::socket s) {
                if (!ec) {
                    serve(std::make_shared<session>(std::move(s)));
                    accept();
                }
            });
        }

        void
        serve(std::shared_ptr<session> s) {
            asio::async_read_until(s->socket,
                                   asio::dynamic_buffer(s->request),
                                   "\r\n\r\n",
                                   [this, s](const asio::error_code &ec, size_t header_len) {
                                       if (ec) {
                                           return;
                                       }
                                       s->response = respond(s->request.substr(0, header_len));
                                       s->request.erase(0, header_len);
                                       asio::async_write(
                                           s->socket,
                                           asio::buffer(s->response),
                                           [this, s](const asio::error_code &write_ec, size_t) {
                                               if (!write_ec) {
                                                   serve(s);
                                               }
                                           });
                                   });
        }

        [[nodiscard]] std::string
        respond(std::string request) const {
            std::transform(request.begin(), request.end(), request.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            size_t first = 0;
            size_t last = 0;
            const auto range = request.find("\r\nrange:");
            if (range == std::string::npos ||
                std::sscanf(request.c_str() + range, "\r\nrange: bytes=%zu-%zu", &first, &last) !=
                    2 ||
                first >= object_.size()) {
                return "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\n\r\n";
            }
            last = std::min(last, object_.size() - 1);
            const std::string body = object_.substr(first, last - first + 1);
            std::string response = "HTTP/1.1 206 Partial Content\r\nETag: \"etag\"\r\n"
                                   "Content-Length: " +
                std::to_string(body.size()) + "\r\nContent-Range: bytes " + std::to_string(first) +
                "-" + std::to_string(last) + "/" + std::to_string(object_.size()) + "\r\n\r\n";
            return request.starts_with("head") ? response : response + body;
        }

        const std::string object_;
        asio::io_context io_;
        asio::ip::tcp::acceptor acceptor_;
        std::thread thread_;
    };

} // namespace

template<typename Client> class s3ClientReadTest : public ::testing::Test {
protected:
    // Read into dst and return what the client reported.
    [[nodiscard]] bool
    read(std::string &dst, size_t offset) {
        std::promise<bool> done;
        auto result = done.get_future();
        client_.getObjectAsync("key",
                               reinterpret_cast<uintptr_t>(dst.data()),
                               dst.size(),
                               offset,
                               [&done](bool success) { done.set_value(success); });
        return result.get();
    }

    rangeServer server_{"0123456789"};
    nixl_b_params_t params_{{"endpoint_override", server_.endpoint()},
                            {"scheme", "http"},
                            {"region", "us-east-1"},
                            {"bucket", "bucket"},
                            {"access_key", "access"},
                            {"secret_key", "secret"}};
    Client client_{&params_};
};

using s3ClientTypes = ::testing::Types<awsS3Client, awsS3CrtClient>;
TYPED_TEST_SUITE(s3ClientReadTest, s3ClientTypes);

TYPED_TEST(s3ClientReadTest, FullRangeSucceeds) {
    std::string dst(6, '-');
    EXPECT_TRUE(this->read(dst, 4));
    EXPECT_EQ(dst, "456789");
}

TYPED_TEST(s3ClientReadTest, RangePastObjectEndFails) {
    const LogMessageCounter errors("S3 read returned 4 of 8 requested bytes");
    std::string dst(8, '-');
    EXPECT_FALSE(this->read(dst, 6));
    EXPECT_EQ(errors.count(), 1u);
}

} // namespace gtest::obj
