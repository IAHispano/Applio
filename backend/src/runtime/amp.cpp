// tch currently exposes only the deprecated CUDA autocast switch. Keep
// selection of the scalar type and nesting balanced on the calling thread.
#include <ATen/autocast_mode.h>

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
