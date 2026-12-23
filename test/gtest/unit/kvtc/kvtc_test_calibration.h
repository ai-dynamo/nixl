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

#ifndef NIXL_TEST_GTEST_UNIT_KVTC_KVTC_TEST_CALIBRATION_H
#define NIXL_TEST_GTEST_UNIT_KVTC_KVTC_TEST_CALIBRATION_H

// Hermetic synthetic KVTC calibrations for the plugin tests: a C++ port of
// kvtc_opt/python/tests/_fixtures.py (build_config_tarball), plus an optional RoPE table.
//
// Geometry:
//   features = 32 per row
//   projections: 0: (16 features, 12 pca) truncated identity over row[0, 16)
//                1: (16 features, 6 pca)  truncated identity over row[16, 32)
//   quant: Fp8 over PCA cols [0, 10), Int4 over PCA cols [10, 18); compressed row = 18 bytes
// Row features therefore map to: 0-9 FP8, 10-11 and 16-21 Int4, 12-15 and 22-31 dropped.
// calibrationSpec can override the PCA widths and quant columns.
//
// RoPE (key calibration only, optional): rope_pairs pairs (2j, 2j+1), j < rope_pairs, all in the
// FP8 region. Pair j at position p rotates by 90 degrees * ((p >> 2j) & 3). Rotations by multiples
// of 90 degrees are exact in BF16, so with a zero mean on the rotated features the round trip
// stays exact, while every position modulo 4^rope_pairs gives different compressed bytes.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nixl::kvtc::test {

constexpr size_t num_features = 32;
constexpr size_t row_bytes = num_features * sizeof(uint16_t);
constexpr size_t sum_pca = 18;
constexpr size_t rope_pairs = 5;
constexpr size_t rope_positions = 4096;

inline uint16_t
toBf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fff + ((bits >> 16) & 1); // round to nearest even; inputs here are exact
    return static_cast<uint16_t>(bits >> 16);
}

inline float
fromBf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out = 0;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct calibrationSpec {
    enum class inputKind { mhaKey, mhaValue, mlaLatent };

    std::array<float, num_features> mean{};
    uint32_t sinkTokens = 0;
    bool rope = false;
    uint32_t proj0Pca = 12; // over row[0, 16)
    uint32_t proj1Pca = 6; // over row[16, 32)
    uint32_t fp8Cols = 10; // PCA cols [0, fp8Cols), one byte each
    uint32_t int4Cols = 8; // PCA cols [fp8Cols, fp8Cols + int4Cols), 4 bits each + 4 bytes min/max
    inputKind input = inputKind::mhaValue;
    uint32_t numLayers = 4;
};

namespace detail {

    class byteWriter {
    public:
        void
        u32(uint32_t value) {
            raw(&value, sizeof(value));
        }

        void
        u16(uint16_t value) {
            raw(&value, sizeof(value));
        }

        void
        f32(float value) {
            raw(&value, sizeof(value));
        }

        void
        raw(const void *data, size_t size) {
            const auto *bytes = static_cast<const char *>(data);
            out.insert(out.end(), bytes, bytes + size);
        }

        std::string out;
    };

    inline std::string
    projection(uint32_t features, uint32_t pca) {
        byteWriter w;
        w.u32(features);
        w.u32(pca);
        for (uint32_t r = 0; r < features; ++r) {
            for (uint32_t c = 0; c < pca; ++c) {
                w.u16(r == c ? toBf16(1.0f) : 0);
            }
        }
        return w.out;
    }

    inline std::string
    basicType(uint32_t columns, uint32_t read_offset, uint32_t write_offset) {
        byteWriter w;
        w.u32(columns);
        w.u32(1);
        for (uint32_t k = 0; k < columns; ++k) {
            w.u32(0); // group id
            w.u32(k); // offset within the group
        }
        w.u32(columns);
        w.u32(read_offset);
        w.u32(write_offset);
        return w.out;
    }

    inline std::string
    ropeTable() {
        byteWriter w;
        w.u32(rope_pairs);
        w.u32(rope_positions * rope_pairs);
        w.u32(rope_pairs);
        for (uint32_t j = 0; j < rope_pairs; ++j) {
            w.u32(2 * j);
            w.u32(2 * j + 1);
            w.u32(j);
        }
        // (cos, sin) for 0, 90, 180 and 270 degrees.
        const std::array<std::pair<float, float>, 4> quarter{
            {{1.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 0.0f}, {0.0f, -1.0f}}};
        for (uint32_t p = 0; p < rope_positions; ++p) {
            for (uint32_t j = 0; j < rope_pairs; ++j) {
                const auto &[c, s] = quarter[(p >> (2 * j)) & 3];
                w.u16(toBf16(c));
                w.u16(toBf16(s));
            }
        }
        return w.out;
    }

    // One ustar member.
    inline void
    tarMember(std::string &out, const std::string &name, const std::string &data) {
        std::array<char, 512> header{};
        std::snprintf(header.data(), 100, "%s", name.c_str());
        std::snprintf(header.data() + 100, 8, "%07o", 0644);
        std::snprintf(header.data() + 108, 8, "%07o", 0);
        std::snprintf(header.data() + 116, 8, "%07o", 0);
        std::snprintf(header.data() + 124, 12, "%011zo", data.size());
        std::snprintf(header.data() + 136, 12, "%011o", 0);
        header[156] = '0';
        std::memcpy(header.data() + 257, "ustar", 6);
        std::memcpy(header.data() + 263, "00", 2);
        std::memset(header.data() + 148, ' ', 8);
        unsigned sum = 0;
        for (const char c : header) {
            sum += static_cast<unsigned char>(c);
        }
        std::snprintf(header.data() + 148, 8, "%06o", sum);
        header[155] = ' ';
        out.append(header.data(), header.size());
        out.append(data);
        out.append((512 - data.size() % 512) % 512, '\0');
    }

} // namespace detail

// Writes a plain .tar calibration archive with the Python fixture's layout.
inline void
writeCalibration(const std::filesystem::path &path, const calibrationSpec &spec) {
    detail::byteWriter mean;
    mean.u32(num_features);
    for (const float m : spec.mean) {
        mean.f32(m);
    }
    std::string tar;
    detail::tarMember(tar, "feature_mean", mean.out);
    detail::tarMember(tar, "projections/0", detail::projection(16, spec.proj0Pca));
    detail::tarMember(tar, "projections/1", detail::projection(16, spec.proj1Pca));
    if (spec.fp8Cols > 0) {
        detail::tarMember(tar, "quant/KvtcFp8", detail::basicType(spec.fp8Cols, 0, 0));
    }
    if (spec.int4Cols > 0) {
        detail::tarMember(
            tar, "quant/KvtcInt4", detail::basicType(spec.int4Cols, spec.fp8Cols, spec.fp8Cols));
    }
    if (spec.sinkTokens > 0) {
        detail::byteWriter sinks;
        sinks.u32(spec.sinkTokens);
        detail::tarMember(tar, "sink_info", sinks.out);
    }
    if (spec.rope) {
        detail::tarMember(tar, "rope", detail::ropeTable());
    }
    const auto layer_width = num_features / spec.numLayers;
    std::string layer_ids;
    for (uint32_t layer = 0; layer < spec.numLayers; ++layer) {
        layer_ids += (layer ? "," : "") + std::to_string(layer);
    }
    const bool mla = spec.input == calibrationSpec::inputKind::mlaLatent;
    const auto tensor = mla ? "latent" :
        (spec.input == calibrationSpec::inputKind::mhaKey ? "key" : "value");
    std::string layout =
        "{\"schema_version\":1,\"calibration_rank\":\"pp000_tp000\",\"cache_kind\":\"" +
        std::string(mla ? "mla" : "mha") + "\",\"tensor\":\"" + tensor +
        "\",\"layer_id_space\":\"model\",\"layer_ids\":[" + layer_ids +
        "],\"num_layers\":" + std::to_string(spec.numLayers) +
        ",\"feature_axes\":[\"layer\"," +
        std::string(mla ? "\"latent_dim\"" : "\"kv_head\",\"head_dim\"") +
        "],\"num_features\":" + std::to_string(num_features) +
        ",\"full_tokens_per_codec_row\":1," +
        (mla ? "\"latent_dim\":" + std::to_string(layer_width) :
               "\"num_kv_heads\":1,\"head_dim\":" + std::to_string(layer_width)) +
        "}";
    detail::tarMember(tar, "input_layout.json", layout);
    tar.append(1024, '\0');
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(tar.data(), static_cast<std::streamsize>(tar.size()));
    if (!file) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

// Writes the rank-selection JSON for rank "pp000_tp000". A null key path means MLA.
inline void
writeRankConfig(const std::filesystem::path &path,
                const std::string &key_archive,
                const std::string &value_archive) {
    const auto key = key_archive.empty() ? std::string("null") : "\"" + key_archive + "\"";
    std::ofstream file(path, std::ios::trunc);
    file << "{\"kvtc_opt_config\": {\"key_cfg_path\": {\"pp000_tp000\": " << key
         << "}, \"value_cfg_path\": {\"pp000_tp000\": \"" << value_archive << "\"}}}\n";
    if (!file) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

// One BF16 row that the pipeline reproduces exactly when it is not a sink row:
// FP8-region values are mean + an E4M3-exact value, the Int4 group spans exactly [0, 15]
// above the mean, and dropped features equal the mean. Sink rows are stored as dense FP8 of
// the raw (RoPE-removed) values, so they are exact only up to FP8 rounding.
inline std::array<uint16_t, num_features>
makeRow(const calibrationSpec &spec, std::mt19937 &random) {
    static constexpr std::array<float, 8> fp8_grid{
        1.0f, -1.0f, 2.0f, 8.0f, -16.0f, 0.5f, -0.25f, 0.0f};
    std::array<uint16_t, num_features> row{};
    std::uniform_int_distribution<int> pick(0, 7);
    std::uniform_int_distribution<int> nibble(0, 15);
    std::array<int, 8> int4{0, 15};
    for (size_t k = 2; k < int4.size(); ++k) {
        int4[k] = nibble(random);
    }
    std::shuffle(int4.begin(), int4.end(), random);
    for (size_t f = 0; f < num_features; ++f) {
        float value = spec.mean[f];
        if (f < 10) {
            value += fp8_grid[pick(random)];
        } else if (f < 12) {
            value += static_cast<float>(int4[f - 10]);
        } else if (f >= 16 && f < 22) {
            value += static_cast<float>(int4[f - 16 + 2]);
        }
        row[f] = toBf16(value);
    }
    return row;
}

} // namespace nixl::kvtc::test

#endif
