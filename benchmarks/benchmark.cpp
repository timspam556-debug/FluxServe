#include "fluxserve/batcher.hpp"
#include <algorithm>
#include <iostream>
using namespace fluxserve;
int main() {
    for (auto size : {1u, 4u, 16u}) {
        Batcher scheduler({size, 1000, std::chrono::microseconds(500)}, [](const Batch& batch) {
            std::this_thread::sleep_for(std::chrono::microseconds(100 + 20*batch.size()));
            return batch;
        });
        auto start = Clock::now();
        std::vector<std::future<Tensor>> pending;
        for (int i=0;i<1000;++i) pending.push_back(scheduler.submit({float(i)}));
        std::vector<double> latency;
        for (auto& f : pending) {
            f.get();
            latency.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
        }
        auto seconds = std::chrono::duration<double>(Clock::now()-start).count();
        std::sort(latency.begin(),latency.end());
        std::cout << "batch=" << size << " throughput=" << 1000/seconds
                  << " req/s burst_p95_ms=" << latency[949] << '\n';
    }
}
