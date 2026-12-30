#include "adapter.hpp"
#include "intervalgrid.hpp"
#include <cstdlib>
#include <cstring>
#include <memory>

static_assert(std::is_same<Scalar, float>::value, "IntervalGrid takes binary32 input");
const char *codec_name() { return "IntervalGrid"; }
static intervalgrid::Grid layout(Shape s) {
    require(s.x <= 65536 && s.y <= 65536 && s.z <= 65536, "Invalid shape");
    return {int(s.z), int(s.y), int(s.x)};
}
static Blob copy_blob(const void *p, size_t n) {
    void *out = std::malloc(n);
    if (!out)
        throw std::bad_alloc();
    std::memcpy(out, p, n);
    return Blob(out, n);
}
Blob compress_api(const Scalar *a, Shape s, double tol) {
    auto b = intervalgrid::encode(a, layout(s), tol);
    return copy_blob(b.data(), b.size());
}
Blob decompress_api(const Blob &b, Shape s) {
    require(b.data != nullptr && b.bytes >= 32, "Missing stream");
    auto p = static_cast<const intervalgrid::Byte *>(b.data);
    auto v = intervalgrid::decode(intervalgrid::Bytes(p, p + b.bytes), layout(s));
    return copy_blob(v.data(), v.size() * sizeof(float));
}
