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

// A pitch pass consumes and returns CPU samples. Its final device-to-host
// copy completes the work before we return to the caller's stream.
#include <c10/core/Event.h>
struct PitchStream {
    c10::cuda::CUDAStream side;
    c10::Event ready{c10::kCUDA};
    std::optional<c10::StreamGuard> guard;
    explicit PitchStream(int device) : side(c10::cuda::getStreamFromPool(false, device)) {
        // Wait for weights loaded on the caller's stream, before it queues
        // encoder work. The pitch stream is replaced with the pitch model.
        ready.record(c10::cuda::getCurrentCUDAStream(device));
        ready.block(side);
    }
};
extern "C" PitchStream* applio_pitch_prepare(int device) noexcept {
    try {
        return new PitchStream(device);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot overlap pitch estimation: %s\n", e.what());
        return nullptr;
    }
}
extern "C" void applio_pitch_enter(PitchStream* p) noexcept {
    try {
        p->guard.emplace(p->side);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Cannot select pitch stream: %s\n", e.what());
    }
}
extern "C" void applio_pitch_leave(PitchStream* p) noexcept { p->guard.reset(); }
extern "C" void applio_pitch_free(PitchStream* p) noexcept { delete p; }
