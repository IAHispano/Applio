// Minimal bridge to LibTorch's stream and RNG-aware CUDA graph API.
// The Rust caller owns the static inputs, output and model for each graph.
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/StreamGuard.h>
#include <cstdio>

struct Capture {
    std::optional<c10::StreamGuard> guard;
    at::cuda::CUDAGraph graph;
    explicit Capture(int device)
        : guard(std::in_place, c10::cuda::getStreamFromPool(false, device)) {
        graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
    }
};

extern "C" Capture* applio_capture_start(int device) noexcept {
    try {
        return new Capture(device);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot start CUDA capture: %s\n", e.what());
        return nullptr;
    }
}

extern "C" bool applio_capture_end(Capture* p) noexcept {
    try {
        p->graph.capture_end();
        p->guard.reset();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot finish CUDA capture: %s\n", e.what());
        return false;
    }
}

extern "C" bool applio_graph_replay(Capture* p) noexcept {
    try {
        p->graph.replay();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot replay CUDA graph: %s\n", e.what());
        return false;
    }
}

extern "C" void applio_graph_free(Capture* p) noexcept { delete p; }
