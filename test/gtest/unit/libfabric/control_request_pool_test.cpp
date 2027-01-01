/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Memory registration keys of the control request pool.
 *
 * Without FI_MR_PROV_KEY the caller chooses the key, and a provider may refuse one that is taken.
 * The domain here does what such a provider does, so the test needs no fabric.
 */

#include "libfabric/libfabric_rail.h"

#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_errno.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <set>

namespace {

constexpr size_t POOL_SIZE = 4;
constexpr size_t CHUNKS = 4;

std::set<uint64_t> live_keys;
size_t registrations = 0;

int
closeRegistration(struct fid *fid) {
    auto *mr = reinterpret_cast<struct fid_mr *>(fid);
    live_keys.erase(mr->key);
    delete mr;
    return 0;
}

struct fi_ops registration_ops = {};

int
registerMemory(struct fid *,
               const void *,
               size_t,
               uint64_t,
               uint64_t,
               uint64_t requested_key,
               uint64_t,
               struct fid_mr **mr,
               void *) {
    if (!live_keys.insert(requested_key).second) {
        return -FI_ENOKEY;
    }
    ++registrations;
    *mr = new struct fid_mr();
    (*mr)->fid.fclass = FI_CLASS_MR;
    (*mr)->fid.ops = &registration_ops;
    (*mr)->key = requested_key;
    return 0;
}

struct fid_domain
refusingDomain(struct fi_ops_mr &mr_ops) {
    registration_ops.size = sizeof(registration_ops);
    registration_ops.close = closeRegistration;
    mr_ops.size = sizeof(mr_ops);
    mr_ops.reg = registerMemory;

    struct fid_domain domain = {};
    domain.fid.fclass = FI_CLASS_DOMAIN;
    domain.mr = &mr_ops;
    return domain;
}

} // namespace

TEST(LibfabricControlRequestPool, RegistersEachChunkUnderItsOwnKey) {
    struct fi_ops_mr mr_ops = {};

    struct fid_domain domain = refusingDomain(mr_ops);
    registrations = 0;
    {
        ControlRequestPool pool(POOL_SIZE, 0);
        ASSERT_EQ(pool.initialize(&domain), NIXL_SUCCESS);

        // No request is released, so every POOL_SIZE requests need one more chunk.
        for (size_t i = 0; i < POOL_SIZE * CHUNKS; ++i) {
            ASSERT_NE(pool.allocate(1, static_cast<uint32_t>(i)), nullptr) << "request " << i;
        }
        EXPECT_EQ(registrations, CHUNKS);
        EXPECT_EQ(live_keys.size(), CHUNKS);
    }

    EXPECT_TRUE(live_keys.empty()) << "a registration outlived the pool";
}
