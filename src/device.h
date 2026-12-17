// The one GPU the engine runs on, and what it can hold.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace ink {

struct DeviceInfo {
    std::string name;
    std::string backend;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;   // 0 when the driver does not report it
    uint64_t max_alloc_bytes = 0;
    uint32_t compute_units = 0;
    std::string sub_group_sizes;
};

// Picks the first Level Zero GPU (Intel Arc). Enables the Level Zero sysman layer first so that the
// card's real free memory can be read; that number is what the memory planner budgets against.
sycl::queue make_queue(bool profiling = false);  // profiling: kernel timestamps for FastEngine::profile
DeviceInfo describe(const sycl::device & dev);

// The Level Zero GPUs in ARCANGEL_DEVICE numbering, and an in-order queue on one of them in a given context
// (tensor parallel: one context holding both cards, so pinned host memory is visible to both).
std::vector<sycl::device> level_zero_gpus();
// tensor parallel without ARCANGEL_TP_DEVS: the two discrete GPUs with the most memory, preferring two of the same
// model (an integrated GPU's global memory is the system's RAM: it is never paired with a card; throws with fewer than
// two cards)
std::vector<int> tp_pick_devices();
sycl::queue make_queue_in(const sycl::context & ctx, const sycl::device & dev, bool profiling = false);

// Level Zero events the host signals, as SYCL events a kernel can depend on: kernels queued behind one wait on the GPU
// (no host round trip) and start ~4 us after signal(). Resolved at run time like the other Level Zero calls; ok() is
// false when the loader or the backend does not offer them.
class HostEvents {
public:
    HostEvents(const sycl::queue & q, int n);
    ~HostEvents();
    HostEvents(const HostEvents &) = delete;
    HostEvents & operator=(const HostEvents &) = delete;
    bool ok() const { return pool_ != nullptr; }
    sycl::event arm(int i);  // reset event i (nothing may still wait on it) and return it for depends_on
    void signal(int i);

private:
    sycl::context ctx_;
    void * pool_ = nullptr;
    std::vector<void *> ev_;
};

// The prompt chunks to try, largest first, when none is set (the first whose buffers fit is used). 2048 only on big
// discrete chips (>= 32 Xe-cores): +4.5% prompt reading on two Arc Pro B70s (issue #13), no gain on a B580
// (G21: -0.6% at 8k, +1.5% at 32k) where the memory is better left to context.
std::vector<int> auto_prompt_chunks(const sycl::device & dev);

// Pinned host memory that GPU kernels can poll while another device or the CPU writes it (Level Zero
// ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED; the default USM host allocation is cached by the GPU, so a spinning kernel
// never sees a later write). flags: 2 = uncached, 4 = write-combined. Free with host_free_raw.
void * host_alloc_uncached(const sycl::context & ctx, size_t bytes, unsigned flags = 2);
void host_free_raw(const sycl::context & ctx, void * p);
// Make existing page-aligned host memory (e.g. shared memory other processes map too) readable by this context's GPUs as
// pinned host memory, at the same address. Undone with host_free_raw (the memory itself stays the caller's). Throws
// where the driver cannot. The context's card must be the only one the process sees (ZE_AFFINITY_MASK): the driver
// binds imported memory to the first card it lists (compute-runtime 26.44).
void host_import(const sycl::context & ctx, void * p, size_t bytes);

}  // namespace ink
