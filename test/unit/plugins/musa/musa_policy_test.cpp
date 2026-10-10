// SPDX-FileCopyrightText: Copyright (c) 2025-2026 MTHREADS CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "test_support.h"
#include "musa/musa_policy.h"

#include <array>
#include <limits>

class FakeRuntime final : public nixl::musa::Runtime {
public:
    int count = 2;
    nixl::musa::PointerAttributes attributes{true, 1};
    bool fail = false;
    mutable int queries = 0;

    int
    deviceCount() const override {
        return count;
    }

    std::optional<nixl::musa::PointerAttributes>
    pointerAttributes(uintptr_t) const override {
        ++queries;
        if (fail) {
            throw std::runtime_error("runtime query failed");
        }
        return attributes;
    }
};

int
main() {
    using nixl::musa::findMusaMemoryType;
    const std::array<const char *, 5> names = {"host", nullptr, "rocm", "musa", "unknown"};
    NIXL_TEST_CHECK(findMusaMemoryType(names, 0) == 3);
    NIXL_TEST_CHECK(!findMusaMemoryType(names, 3));
    std::array<const char *, 65> too_many{};
    too_many[64] = "musa";
    NIXL_TEST_CHECK(!findMusaMemoryType(too_many, 0));

    auto runtime = std::make_shared<FakeRuntime>();
    auto validator = nixl::musa::makeDeviceValidator(runtime);
    nixlBlobDesc desc;
    const auto validate = [&](nixl_mem_t type) {
        return nixl::ucx::validateMemoryDescriptor(desc, type, validator);
    };
    desc.addr = 4096;
    desc.len = 64;
    desc.devId = 1;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_SUCCESS);
    NIXL_TEST_CHECK(validate(DRAM_SEG) == NIXL_SUCCESS);
    NIXL_TEST_CHECK(runtime->queries == 1);
    NIXL_TEST_CHECK(validate(FILE_SEG) == NIXL_ERR_NOT_SUPPORTED);
    NIXL_TEST_CHECK(validate(OBJ_SEG) == NIXL_ERR_NOT_SUPPORTED);
    NIXL_TEST_CHECK(validate(BLK_SEG) == NIXL_ERR_NOT_SUPPORTED);
    desc.devId = 0;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    desc.devId = std::numeric_limits<uint64_t>::max();
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    desc.devId = 1;
    runtime->attributes.device_memory = false;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    runtime->attributes = {true, -1};
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    runtime->attributes = {true, 1};
    runtime->fail = true;
    checkThrows([&] { (void)validate(VRAM_SEG); });
    runtime->fail = false;
    desc.len = 0;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    desc.len = 64;
    desc.addr = std::numeric_limits<uintptr_t>::max() - 3;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    desc.addr = 0;
    NIXL_TEST_CHECK(validate(DRAM_SEG) == NIXL_ERR_INVALID_PARAM);
    runtime->count = 0;
    checkThrows([&] { (void)nixl::musa::makeDeviceValidator(runtime); });
    checkThrows([] { (void)nixl::musa::makeDeviceValidator(nullptr); });
    std::weak_ptr<const nixl::musa::Runtime> lifetime = runtime;
    runtime.reset();
    NIXL_TEST_CHECK(!lifetime.expired());
    desc.addr = 4096;
    NIXL_TEST_CHECK(validate(VRAM_SEG) == NIXL_SUCCESS);
    validator = {};
    NIXL_TEST_CHECK(lifetime.expired());
    std::cout << "MUSA policy checks passed\n";
}
