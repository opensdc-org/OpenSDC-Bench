// Round-trip, error-bound and malformed-input regression tests.
#include "intervalgrid.hpp"
#include <iostream>
#include <random>
using namespace intervalgrid;

template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Expected rejection");
}

int main() {
    std::mt19937 rng(107);
    unsigned tests = 0;
    for (auto g : std::vector<Grid>{{1, 1, 1},
                                    {1, 1, 51},
                                    {1, 59, 64},
                                    {2, 3, 5},
                                    {11, 12, 13},
                                    {17, 22, 61},
                                    {4, 32, 64}}) {
        for (int pattern = 0; pattern < 7; pattern++) {
            std::vector<float> field(g.count());
            for (size_t j = 0; j < field.size(); j++) {
                double t = double(j) / g.count();
                switch (pattern) {
                case 0:
                    field[j] = 0;
                    break;
                case 1:
                    field[j] = -13.75f;
                    break;
                case 2:
                    field[j] = float(std::sin(140 * t) + t);
                    break;
                case 3:
                    field[j] = float((int(rng() % 10000) - 5000) * .003);
                    break;
                case 4:
                    field[j] = (j % 51) ? 0.f : .123f;
                    break;
                case 5:
                    field[j] = float(1.e7 + 10 * t);
                    break;
                case 6:
                    field[j] = float(5.e-41 * t);
                    break;
                }
            }
            auto mm = std::minmax_element(field.begin(), field.end());
            double range = double(*mm.second) - *mm.first;
            for (double alpha : {.1, .01, .001, .0001, 0.}) {
                auto original = field;
                auto bytes = encode(field.data(), g, alpha * range);
                require(original == field && encode(field.data(), g, alpha * range) == bytes);
                auto result = decode(bytes, g);
                require(result.size() == field.size());
                for (size_t j = 0; j < field.size(); j++) {
                    require(std::isfinite(result[j]) &&
                            std::abs(double(result[j]) - field[j]) <= alpha * range);
                }
                rejects([&] { decode(bytes, {g.z + 1, g.y, g.x}); });
                bytes.pop_back();
                rejects([&] { decode(bytes, g); });
                ++tests;
            }
        }
    }
    const float bad[] = {std::numeric_limits<float>::quiet_NaN(), 0};
    rejects([&] { encode(bad, {1, 1, 2}, .1); });
    rejects([&] { encode(bad, {1, 0, 2}, .1); });
    rejects([&] { decode(Bytes{}, {1, 1, 1}); });
    std::cout << tests << " round trips and failure cases passed\n";
}
