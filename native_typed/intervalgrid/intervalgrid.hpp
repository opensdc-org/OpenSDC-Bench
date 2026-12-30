#pragma once
// IntervalGrid. Single-threaded, range-relative scientific-array compression.
// Yihao WANG. Self-contained C++17, for finite binary32 grids.
// All decoding parameters are stored in the stream. The format uses
// little-endian integers; the probability tables start afresh on every field.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace intervalgrid {
using Byte = unsigned char;
using Bytes = std::vector<Byte>;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
static void require(bool ok) {
    if (!ok)
        throw std::runtime_error("invalid grid or stream");
}
struct Grid {
    int z, y, x;
    std::size_t count() const {
        require(z > 0 && y > 0 && x > 0 && x <= 65536 && y <= 65536 && z <= 65536);
        auto n = std::size_t(z) * y * x;
        require(n <= 400000000);
        return n;
    }
};
struct Context {
    u32 a = 1, b = 1;
    void observe(int bit) {
        (bit ? b : a) += 4;
        if (a + b >= 64000) {
            a = (a + 1) / 2;
            b = (b + 1) / 2;
        }
    }
};
template <bool reading> struct BitIO {
    u32 lo = 0, hi = ~u32(0), code = 0;
    const Bytes *src = nullptr;
    Bytes out;
    std::size_t pos = 0;
    explicit BitIO(const Bytes *data = nullptr) : src(data) {}
    Byte get() {
        require(src && pos < src->size());
        return (*src)[pos++];
    }
    u32 number(u32 val) {
        if constexpr (reading)
            val = 0;
        for (int i = 0; i < 32; i += 8) {
            if constexpr (reading)
                val |= u32(get()) << i;
            else
                out.push_back(Byte(val >> i));
        }
        return val;
    }
    float real(float v) {
        u32 u = 0;
        std::memcpy(&u, &v, 4);
        u = number(u);
        std::memcpy(&v, &u, 4);
        return v;
    }
    void start() {
        if constexpr (reading)
            for (int i = 0; i < 4; i++)
                code = code * 256 + get();
    }
    void finish() {
        if constexpr (reading)
            require(pos == src->size() && lo == code);
        else
            for (int i = 24; i >= 0; i -= 8)
                out.push_back(Byte(lo >> i));
    }
    int bit(Context &c, int symbol) {
        u32 split = lo + u32(u64(hi - lo) * c.a / (c.a + c.b));
        if constexpr (reading)
            symbol = (code > split);
        if (symbol)
            lo = split + 1;
        else
            hi = split;
        c.observe(symbol);
        while ((lo >> 24) == (hi >> 24)) {
            if constexpr (reading)
                code = code * 256 + get();
            else
                out.push_back(Byte(hi >> 24));
            lo <<= 8;
            hi = hi * 256 + 255;
        }
        return symbol;
    }
};

// Insert successive midpoints on each coordinate. Coarse approximations
// receive a smaller error budget, since they will be reused as predictors.
template <bool dec>
void refine(BitIO<dec> &io, Grid g, const float *a, float *dst, double low, double scale,
            double alpha) {
    int dims[] = {g.z, g.y, g.x};
    int strides[] = {g.x * g.y, g.x, 1};
    std::vector<Context> model(36 * 500 * 3);
    std::vector<float> exact;
    if constexpr (!dec) {
        exact.resize(g.count());
        dst = exact.data();
    }
    auto point = [&](size_t i, double pred, double tol, int ctx) {
        int residual = 0;
        if constexpr (!dec)
            residual = int(std::round((a[i] - pred) / (2 * tol)));
        auto tab = model.data() + ctx * 36;
        int sign = 0, amplitude = 0;
        if (io.bit(tab[0], residual != 0)) {
            sign = io.bit(tab[1], residual < 0);
            int e = 0;
            while (io.bit(tab[2 + e], std::abs(residual) >= (2 << e))) {
                ++e;
                require(e < 14);
            }
            amplitude = 1;
            for (int j = e - 1; j >= 0; j--)
                amplitude = amplitude * 2 + io.bit(tab[17 + j], (std::abs(residual) >> j) & 1);
        }
        dst[i] =
            float(std::clamp(pred + (sign ? -1. : 1.) * amplitude * 2 * tol, low, low + scale));
        if constexpr (!dec)
            require(std::abs(double(dst[i]) - a[i]) <= alpha * scale);
        return amplitude;
    };
    point(0, low, .1 * alpha * scale, 0);
    for (int level = 15; level >= 0; --level) {
        int step = 1 << level;
        int skip[] = {2 * step, 2 * step, 2 * step};
        for (int pass = 0; pass < 3; pass++) {
            int ax = 2 - pass;
            if (step >= dims[ax]) {
                skip[ax] = step;
                continue;
            }
            int off[] = {0, 0, 0};
            off[ax] = step;
            double frac = level >= 3   ? .48
                          : level == 2 ? .72
                          : level == 1 ? .82
                          : pass == 0  ? .91
                          : pass == 1  ? .96
                                       : 1.;
            double tol = (alpha == .001 ? .9996 : .99996) * alpha * scale * frac;
            int prev = 0;
            for (int z = off[0]; z < g.z; z += skip[0])
                for (int y = off[1]; y < g.y; y += skip[1])
                    for (int x = off[2]; x < g.x; x += skip[2]) {
                        int pos = ax == 0 ? z : ax == 1 ? y : x;
                        int i = (z * g.y + y) * g.x + x, d = step * strides[ax];
                        double l = dst[i - d], r = pos + step < dims[ax] ? dst[i + d] : l;
                        double p = .5 * (l + r);
                        int sd = int(std::min(6.0, std::abs(l - r) / tol));
                        int ctx =
                            1 + ((std::min(level, 6) * 3 + pass) * 7 + sd) * 3 + std::min(prev, 2);
                        // Both neighbors precede this point in the current pass.
                        // Large deviations from the prediction indicate a rough region.
                        int rough = 0;
                        if (x >= skip[2])
                            rough += std::abs(double(dst[i - skip[2]]) - p) > 1.3 * tol;
                        if (y >= skip[1])
                            rough += std::abs(double(dst[i - g.x * skip[1]]) - p) > 1.3 * tol;
                        prev = point(i, p, tol, 3 * ctx + rough);
                    }
            skip[ax] = step;
        }
    }
}
inline Bytes encode(const float *a, Grid g, double tolerance) {
    const auto n = g.count();
    require(a != nullptr && std::isfinite(tolerance) && tolerance >= 0);
    float low = a[0], high = a[0];
    for (size_t j = 0; j < n; j++) {
        require(std::isfinite(a[j]));
        low = std::min(low, a[j]);
        high = std::max(high, a[j]);
    }
    const double scale = double(high) - low;
    const double magnitude = std::max(std::abs(double(high)), std::abs(double(low)));
    u32 mode = 0;
    if (scale == 0)
        mode = 1;
    else if (tolerance >= scale * .1)
        mode = 2;
    else if (tolerance >= scale * .01)
        mode = 3;
    else if (tolerance >= scale * .001)
        mode = 4;
    const double alpha = mode == 2 ? .1 : mode == 3 ? .01 : .001;
    if (mode > 1 && (alpha * scale < .0006 * magnitude || alpha * scale < 1.e-38))
        mode = 0;
    BitIO<false> io;
    io.number(0x32474959);
    io.number(g.z);
    io.number(g.y);
    io.number(g.x);
    io.real(low);
    io.real(high);
    io.number(mode);
    if (!mode)
        for (size_t j = 0; j < n; j++)
            io.real(a[j]);
    if (mode > 1)
        refine(io, g, a, nullptr, low, scale, alpha);
    io.finish();
    return std::move(io.out);
}
inline std::vector<float> decode(const Bytes &data, Grid expected) {
    BitIO<true> io(&data);
    require(io.number(0) == 0x32474959);
    Grid g = {int(io.number(0)), int(io.number(0)), int(io.number(0))};
    require(g.z == expected.z && g.y == expected.y && g.x == expected.x);
    float low = io.real(0), high = io.real(0);
    const double scale = double(high) - low;
    u32 v = io.number(0);
    require(v <= 4 && std::isfinite(scale) && scale >= 0 && (v == 1) == (scale == 0));
    std::vector<float> out(g.count(), low);
    if (!v)
        for (auto &x : out)
            x = io.real(0);
    io.start();
    if (v > 1)
        refine(io, g, nullptr, out.data(), low, scale, v == 2 ? .1 : v == 3 ? .01 : .001);
    io.finish();
    return out;
}
} // namespace intervalgrid
