// Standalone quality pass for one Hurricane snapshot-48 field.
// Run after the native timing pass, on the identical unmodified input.
#include "lfcquality/lfcquality.h"
#include "intervalgrid.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <fstream>

int main(int argc, char **argv) {
    using namespace intervalgrid;
    try {
        require(argc == 2 || argc == 3);
        double alpha = argc == 3 ? std::stod(argv[2]) : .1;
        require(alpha == .1 || alpha == .01 || alpha == .001);
        constexpr Grid g{100, 500, 500};
        size_t n = g.count();
        std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
        require(size_t(in.tellg()) == n * sizeof(float));
        in.seekg(0);
        std::vector<float> x(n);
        require(bool(in.read(reinterpret_cast<char *>(x.data()), n * sizeof(float))));
        auto mm = std::minmax_element(x.begin(), x.end());
        double tolerance = alpha * (double(*mm.second) - *mm.first);
        auto stream = encode(x.data(), g, tolerance);
        auto y = decode(stream, g);
        auto opts = lfq_default_options();
        opts.metrics = LFQ_METRIC_ALL;
        opts.threads = 1;
        opts.fft_threads = 1;
        lfq_field a = {x.data(), n, LFQ_FLOAT32, 3, {g.z, g.y, g.x}};
        lfq_field b = {y.data(), n, LFQ_FLOAT32, 3, {g.z, g.y, g.x}};
        lfq_result *result = nullptr;
        auto t = std::chrono::steady_clock::now();
        if (lfq_analyze(&a, &b, &opts, &result) != 0)
            throw std::runtime_error(lfq_error_message());
        auto summary = lfq_result_summary(result);
        auto freq = lfq_result_spectrum(result);
        require(summary && freq && freq->status == LFQ_STATUS_OK);
        require(summary->nrmse_status == LFQ_STATUS_OK && summary->ssim_status == LFQ_STATUS_OK);
        require(summary->pcc_status == LFQ_STATUS_OK && summary->psnr_status == LFQ_STATUS_OK);
        require(summary->max_abs_error <= tolerance);
        size_t count = 0;
        auto acf = lfq_result_acf(result, &count);
        require(acf && count == 12);
        double delta = 0, autocorr = 0;
        for (size_t j = 0; j < count; j++) {
            require(acf[j].reconstructed_status == LFQ_STATUS_OK &&
                    acf[j].original_status == LFQ_STATUS_OK &&
                    acf[j].error_status == LFQ_STATUS_OK);
            delta += std::abs(acf[j].delta);
            autocorr += std::abs(acf[j].error);
        }
        double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        auto &v = *summary;
        std::cout << std::setprecision(17) << stream.size() << "," << v.rmse << "," << v.nrmse
                  << "," << v.psnr_db << "," << v.pcc << "," << v.one_minus_pcc << "," << v.ssim
                  << "," << v.mean_error << "," << v.max_abs_error << "," << freq->power_relative_l1
                  << "," << freq->power_relative_l2 << "," << freq->fourier_relative_l2 << ","
                  << autocorr / count << "," << delta / count << "," << elapsed << std::endl;
        lfq_result_free(result);
    } catch (std::exception const &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
