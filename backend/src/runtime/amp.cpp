// tch currently exposes only the deprecated CUDA autocast switch. Keep
// selection of the scalar type and nesting balanced on the calling thread.
#include <ATen/autocast_mode.h>
#include <ATen/Context.h>

// Portable builds can be compiled with CPU headers and run with HIP.
// Query the loaded LibTorch hooks instead of testing a build-time macro.
extern "C" bool applio_is_rocm() noexcept {
    return at::Context::hasROCM();
}

extern "C" int applio_amp_enter(bool bfloat16) noexcept {
    auto previous = static_cast<int>(at::autocast::get_autocast_dtype(at::kCUDA));
    if (at::autocast::is_autocast_enabled(at::kCUDA)) previous |= 0x100;
    at::autocast::set_autocast_dtype(at::kCUDA, bfloat16 ? at::kBFloat16 : at::kHalf);
    at::autocast::set_autocast_enabled(at::kCUDA, true);
    at::autocast::increment_nesting();
    return previous;
}

extern "C" void applio_amp_leave(int previous) noexcept {
    if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
    at::autocast::set_autocast_enabled(at::kCUDA, (previous & 0x100) != 0);
    at::autocast::set_autocast_dtype(at::kCUDA, static_cast<at::ScalarType>(previous & 0xff));
}

// tch exposes the default 0.01 slope only. Use ATen's fused kernel for
// the RVC residual blocks, including the corresponding autograd rule.
#include <ATen/ops/leaky_relu.h>
extern "C" at::Tensor* applio_leaky_relu(const at::Tensor* x, double slope) noexcept {
    try {
        return new at::Tensor(at::leaky_relu(*x, slope));
    } catch (...) {
        return nullptr;
    }
}

// tch does not expose ATen's multi-tensor CUDA optimizer yet.
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_fused_adamw.h>
#include <ATen/ops/full.h>
#include <ATen/ops/stack.h>
#include <cmath>
#include <cstdio>

struct AdamParameter {
    const at::Tensor *weight, *first, *second;
};

extern "C" double applio_adamw(const AdamParameter* params, size_t count,
                               double step, double lr, double b1, double b2,
                               double eps, double scale) noexcept {
    try {
        std::vector<at::Tensor> weights, grads, first, second;
        for (size_t i = 0; i < count; ++i) {
            const auto& p = params[i];
            if (!p.weight->grad().defined()) continue;
            weights.push_back(*p.weight);
            grads.push_back(p.weight->grad());
            first.push_back(*p.first);
            second.push_back(*p.second);
        }
        if (grads.empty()) return -1;
        const double norm = at::stack(at::_foreach_norm(grads)).norm().item<double>() / scale;
        if (!std::isfinite(norm)) return norm;

        // All layers share a step. ATen reads the already incremented value.
        auto options = weights.front().options();
        std::vector<at::Tensor> steps(weights.size(), at::full({}, step, options));
        std::optional<at::Tensor> grad_scale;
        if (scale != 1.) grad_scale = at::full({}, scale, options);
        at::_fused_adamw_(weights, grads, first, second, {}, steps,
                          lr, b1, b2, 0.01, eps, false, false, grad_scale);
        return norm;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CUDA AdamW failed: %s\n", e.what());
        return -2;
    }
}
