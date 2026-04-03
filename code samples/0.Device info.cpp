#include <iostream>
#include <sycl/sycl.hpp>

int main() {
    sycl::queue q;

    try {
        q = sycl::queue(sycl::gpu_selector_v);
    }
    catch (const sycl::exception&) {
        q = sycl::queue(sycl::default_selector_v);
    }

    const auto device = q.get_device();

    std::cout << "Device: "
              << device.get_info<sycl::info::device::name>() << '\n';
    std::cout << "Is GPU: "
              << (device.is_gpu() ? "yes" : "no") << '\n';

    const auto global_mem = device.get_info<sycl::info::device::global_mem_size>();
    std::cout << "Global Memory: "
              << global_mem / (1024 * 1024 * 1024)
              << " GB\n";

    const auto local_mem = device.get_info<sycl::info::device::local_mem_size>();
    std::cout << "Local Memory per work-group: "
              << local_mem / 1024
              << " KB\n";

    const size_t max_wg_size = device.get_info<sycl::info::device::max_work_group_size>();
    std::cout << "Max work-group size: "
              << max_wg_size
              << " threads\n";

    const auto max_compute_units = device.get_info<sycl::info::device::max_compute_units>();
    std::cout << "Max compute units: "
              << max_compute_units
              << '\n';

    return 0;
}
