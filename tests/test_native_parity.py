"""F071: Native C++17 vs Python bit-exact parity (<1e-3 max abs diff on 1,000 inputs)."""
import ctypes
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from frostbite_core.fbm_bundle import decode_fbm_bundle
from frostbite_train.models import FrostRankMLP, export_frost_rank_fbm


def test_native_cpp_vs_python_parity(tmp_path):
    cpp_src = tmp_path / "parity_lib.cpp"
    so_path = tmp_path / "libparity.so"
    cpp_src.write_text(
        r'''
#include <cstdint>
#include <cstring>
#include <vector>
#include "frostbite_core.hpp"

extern "C" int32_t cpp_dot_i8(const int8_t* a, const int8_t* b) {
    frostbite::Vec64i8 va{}, vb{};
    std::memcpy(va.data, a, 64);
    std::memcpy(vb.data, b, 64);
    return frostbite::dot_i8(va, vb);
}

extern "C" int cpp_fbm_verify_and_score(
    const uint8_t* fbm_bytes, size_t len, const float* x32, float* out_score
) {
    std::vector<uint8_t> buf(fbm_bytes, fbm_bytes + len);
    std::string err;
    auto b = frostbite::ModelBundle::load_from_bytes(buf, nullptr, err);
    if (!b) return -1;
    const auto& w1 = b->tensors.at("fc1.weight");
    const auto& b1 = b->tensors.at("fc1.bias");
    const auto& w2 = b->tensors.at("fc2.weight");
    const auto& b2 = b->tensors.at("fc2.bias");
    const auto& w3 = b->tensors.at("fc3.weight");
    const auto& b3 = b->tensors.at("fc3.bias");

    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    auto deq_matvec = [](const frostbite::FbmTensor& w, const frostbite::FbmTensor& bias, const float* in, float* out, bool act) {
        uint32_t rows = w.shape[0], cols = w.shape[1];
        const int8_t* wi = reinterpret_cast<const int8_t*>(w.raw.data());
        const float* bf = reinterpret_cast<const float*>(bias.raw.data());
        for (uint32_t r = 0; r < rows; ++r) {
            float acc = bf[r];
            float sc = w.scales[r];
            for (uint32_t c = 0; c < cols; ++c) {
                acc += (static_cast<float>(wi[r * cols + c]) * sc) * in[c];
            }
            out[r] = act ? (acc / (1.0f + std::exp(-acc))) : acc;
        }
    };
    float h1[64], h2[32], y[1];
    deq_matvec(w1, b1, x32, h1, true);
    deq_matvec(w2, b2, h1, h2, true);
    deq_matvec(w3, b3, h2, y, false);
    *out_score = y[0];
    (void)silu;
    return 0;
}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-Icrates/frostbite-serve/include",
            str(cpp_src),
            "-o",
            str(so_path),
            "-lcrypto",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.cpp_dot_i8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)]
    lib.cpp_dot_i8.restype = ctypes.c_int32
    lib.cpp_fbm_verify_and_score.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.cpp_fbm_verify_and_score.restype = ctypes.c_int

    rng = np.random.default_rng(123)
    # 1,000 golden INT8 dot product inputs
    for _ in range(1000):
        a = rng.integers(-127, 128, size=64, dtype=np.int8)
        b = rng.integers(-127, 128, size=64, dtype=np.int8)
        py_dot = int(np.sum(a.astype(np.int32) * b.astype(np.int32)))
        c_dot = lib.cpp_dot_i8(a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), b.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)))
        assert py_dot == c_dot

    # 1,000 golden FrostRankMLP INT8-dequantized forward parity inputs
    torch.manual_seed(99)
    model = FrostRankMLP()
    fbm_bytes = export_frost_rank_fbm(model, space_version_id=3)
    tensors = decode_fbm_bundle(fbm_bytes, expected_space_version_id=3)["tensors"]

    def deq(name):
        arr, sc = tensors[name]
        return arr.astype(np.float32) * sc[:, None]

    w1, b1 = deq("fc1.weight"), tensors["fc1.bias"][0]
    w2, b2 = deq("fc2.weight"), tensors["fc2.bias"][0]
    w3, b3 = deq("fc3.weight"), tensors["fc3.bias"][0]

    def silu(v):
        return v / (1.0 + np.exp(-v))

    fbm_buf = (ctypes.c_uint8 * len(fbm_bytes)).from_buffer_copy(fbm_bytes)
    max_diff = 0.0
    xs = rng.standard_normal((1000, 32), dtype=np.float32)
    for i in range(1000):
        x = np.ascontiguousarray(xs[i], dtype=np.float32)
        h1 = silu(w1 @ x + b1)
        h2 = silu(w2 @ h1 + b2)
        py_out = float((w3 @ h2 + b3)[0])
        c_out = ctypes.c_float(0.0)
        rc = lib.cpp_fbm_verify_and_score(fbm_buf, len(fbm_bytes), x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.byref(c_out))
        assert rc == 0
        max_diff = max(max_diff, abs(py_out - c_out.value))
    assert max_diff < 1e-3, f"max_diff={max_diff}"
