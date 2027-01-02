/*
 * SPDX-FileCopyrightText: Copyright (c) 2027 Filipe Oliveira. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils/replay_payload.h"
#include "utils/scope_guard.h"

#include <cstdlib>
#include <iostream>
#include <unistd.h>

namespace {
void
require(bool ok) {
    if (!ok) {
        throw std::runtime_error("payload test failed");
    }
}

template<typename F>
void
reject(F operation) {
    try {
        operation();
    }
    catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid payload accepted");
}
} // namespace

int
main() try {
    using namespace nixlbench;
    char path[] = "nixlbench-payload-XXXXXX";
    const auto fd = mkstemp(path);
    require(fd != -1);
    auto cleanup = make_scope_guard([&] {
        close(fd);
        unlink(path);
    });

    const Payload fixture{0x00, 0x7f, 0xaa, 0xbb, 0xff, 0x80, 0x01, 0x00};
    auto append = [&](size_t i, size_t count) {
        require(write(fd, fixture.data() + i, count) == static_cast<ssize_t>(count));
    };
    reject([&] { readPayload(path, 4, 2, 8); }); // empty
    append(0, 4);
    reject([&] { readPayload(path, 4, 2, 8); }); // short but aligned
    append(4, 3);
    reject([&] { readPayload(path, 4, 2, 8); }); // partial block
    append(7, 1);
    const auto data = readPayload(path, 4, 2, 8);
    require(data == fixture);
    require(payloadFingerprint(Payload{'a'}) == 0xaf63dc4c8601ec8cULL);
    reject([&] { readPayload(path, 4, 2, 7); });
    reject([&] { readPayload(path, 0, 2, 8); });
    reject([&] { readPayload(path, 4, 0, 8); });
    reject([&] { readPayload(path, 2, SIZE_MAX / 2 + 1, SIZE_MAX); });
    append(0, 1);
    reject([&] { readPayload(path, 4, 2, 12); }); // trailing byte
    reject([&] { readPayload(std::string(path) + "/missing", 4, 2, 8); });

    for (bool write_op : {false, true}) {
        auto initiator = initialPayload(data, true, write_op);
        auto target = initialPayload(data, false, write_op);
        auto &src = write_op ? initiator : target;
        auto &dst = write_op ? target : initiator;
        verifyPayload(data, src);
        for (size_t i = 0; i < src.size(); ++i) {
            require((src[i] ^ dst[i]) == 0xff);
        }
        reject([&] { verifyPayload(data, dst); });
        std::copy(src.begin(), src.end() - 1, dst.begin());
        reject([&] { verifyPayload(data, dst); });
        dst = src;
        verifyPayload(data, dst);
        std::swap_ranges(dst.begin(), dst.begin() + 4, dst.begin() + 4);
        reject([&] { verifyPayload(data, dst); });
        for (size_t i = 0; i < src.size(); ++i) {
            dst = src;
            dst[i] ^= 1;
            reject([&] { verifyPayload(data, dst); });
        }
        dst.pop_back();
        reject([&] { verifyPayload(data, dst); });
    }
}

catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
