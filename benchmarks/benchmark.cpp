#include "fluxserve/batcher.hpp"
#include "fluxserve/mlp.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
using namespace fluxserve;

struct Result { double throughput, p50, p95, p99; std::size_t batches; };
Result run(std::size_t size, bool adaptive, bool neural, bool burst, bool learned=false, const Mlp* trained=nullptr) {
    constexpr int n = 1000;
    Mlp model(64,128,16);
    Batcher scheduler({size, n, std::chrono::microseconds(500), adaptive, learned}, [&](const Batch& batch) {
        if (trained) return (*trained)(batch);
        if (neural) return model(batch);
        std::this_thread::sleep_for(std::chrono::microseconds(100 + 20*batch.size()));
        return batch;
    });
    std::vector<std::future<Tensor>> pending;
    std::vector<Clock::time_point> sent(n);
    std::vector<double> latency(n);
    auto start = Clock::now();
    // A dedicated collector observes completion independently of arrivals.
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t available = 0;
    bool done = false;
    pending.reserve(n);
    std::jthread collector([&] {
        for (int i=0;i<n;++i) {
            std::future<Tensor> f;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock,[&]{return available>std::size_t(i)||done;});
                if (available<=std::size_t(i)) return;
                f=std::move(pending[i]);
            }
            f.get();
            latency[i]=std::chrono::duration<double,std::milli>(Clock::now()-sent[i]).count();
        }
    });
    for (int i=0;i<n;++i) {
        if (!burst) std::this_thread::sleep_until(start+std::chrono::microseconds(250*i));
        sent[i]=Clock::now();
        auto future=scheduler.submit(Tensor(64,0.1f));
        {
            std::lock_guard lock(mutex);
            pending.push_back(std::move(future));
            ++available;
        }
        changed.notify_one();
    }
    { std::lock_guard lock(mutex); done=true; }
    changed.notify_one();
    collector.join();
    auto seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::sort(latency.begin(),latency.end());
    return {n/seconds,latency[499],latency[949],latency[989],scheduler.metrics().batches};
}
int main(int argc,char** argv) {
    std::vector<Mlp> trained;
    for(int i=1;i<argc;++i) trained.push_back(Mlp::load(argv[i]));
    std::cout<<"backend,load,policy,max_batch,req_per_second,p50_ms,p95_ms,p99_ms,batches\n";
    for(std::size_t backend=0;backend<2+trained.size();++backend) for(bool burst:{true,false})
        for(auto size:{1u,4u,16u}) for(int policy=0;policy<3;++policy) {
            bool adaptive=policy==1, learned=policy==2;
            if(size==1 && policy!=0) continue;
            const auto r=run(size,adaptive,backend==1,burst,learned,backend>=2?&trained[backend-2]:nullptr);
            std::cout<<std::fixed<<std::setprecision(3)
                <<(backend==0?"synthetic":backend==1?"mlp":std::string("trained_")+std::to_string(backend-2))<<','<<(burst?"burst":"steady")<<','
                <<(learned?"learned":adaptive?"adaptive":"fixed")<<','<<size<<','<<r.throughput<<','
                <<r.p50<<','<<r.p95<<','<<r.p99<<','<<r.batches<<'\n';
        }
}
