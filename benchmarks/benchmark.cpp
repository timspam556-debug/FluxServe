#include "fluxserve/batcher.hpp"
#include "fluxserve/mlp.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <random>
#include <string>
#include <tuple>
#include <cmath>
#include <ctime>
#include <limits>
#ifdef __linux__
#include <sys/resource.h>
#endif
using namespace fluxserve;

struct Result {
    double throughput, p50, p95, p99;
    std::size_t batches;
    double actual_arrival_rate, p999, cpu_ms;
    std::size_t completed, rejected, failed, budget_violations;
    long peak_rss_kib;
};
long process_peak_rss_kib() {
#ifdef __linux__
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) return usage.ru_maxrss;
#endif
    return -1;
}
Result run(std::size_t size, bool adaptive, bool neural, bool burst, bool learned, const Mlp* trained, int n, int warmup, int interval_us, int capacity, int budget_us) {
    Mlp model(64,128,16);
    Batcher scheduler({size, static_cast<std::size_t>(capacity), std::chrono::microseconds(500), adaptive, learned, std::chrono::microseconds(budget_us)}, [&](const Batch& batch) {
        if (trained) return (*trained)(batch);
        if (neural) return model(batch);
        std::this_thread::sleep_for(std::chrono::microseconds(100 + 20*batch.size()));
        return batch;
    });
    // Warm up the exact same scheduler/backend before starting the clock.
    for (int i=0;i<warmup;++i) scheduler.submit(Tensor(64,0.1f)).get();
    const auto initial = scheduler.metrics();
    std::vector<std::future<Tensor>> pending;
    std::vector<Clock::time_point> sent(n);
    std::vector<double> latency(n, std::numeric_limits<double>::quiet_NaN());
    const auto cpu_start = std::clock();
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
            if (f.valid()) {
                try {
                    f.get();
                    latency[i]=std::chrono::duration<double,std::milli>(Clock::now()-sent[i]).count();
                } catch (const std::exception&) {
                    // Backend failures are accounted for separately by scheduler metrics.
                }
            }
        }
    });
    for (int i=0;i<n;++i) {
        if (!burst) std::this_thread::sleep_until(start+std::chrono::microseconds(static_cast<long long>(interval_us)*i));
        sent[i]=Clock::now();
        std::future<Tensor> future;
        try {
            future=scheduler.submit(Tensor(64,0.1f));
        } catch (const std::runtime_error&) {
            // Bounded queue rejection: leave the future invalid, preserve input trace.
        }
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
    const double cpu_ms = 1000. * (std::clock()-cpu_start) / CLOCKS_PER_SEC;
    const auto final = scheduler.metrics();
    const auto completed = final.completed-initial.completed;
    const auto rejected = final.rejected-initial.rejected;
    const auto failed = final.failed-initial.failed;
    latency.erase(std::remove_if(latency.begin(),latency.end(),[](double x){return !std::isfinite(x);}),latency.end());
    if (latency.size()!=completed || completed+rejected+failed!=static_cast<std::size_t>(n) || latency.empty())
        throw std::runtime_error("invalid request accounting or no completed requests");
    const auto violations = std::count_if(latency.begin(),latency.end(),[&](double x){return x*1000>budget_us;});
    std::sort(latency.begin(),latency.end());
    auto percentile = [&](double q) { return latency[static_cast<std::size_t>(std::ceil(q*latency.size()))-1]; };
    const auto arrival_seconds = std::chrono::duration<double>(sent.back()-sent.front()).count();
    return {completed/seconds,percentile(.5),percentile(.95),percentile(.99),final.batches-initial.batches,arrival_seconds>0?(n-1)/arrival_seconds:0,percentile(.999),cpu_ms,completed,rejected,failed,static_cast<std::size_t>(violations),process_peak_rss_kib()};
}
int main(int argc,char** argv) {
    std::vector<Mlp> trained;
    unsigned seed=42;
    int n=1000, warmup=100, interval_us=250, capacity=0, budget_us=2000;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        if(arg=="--seed" || arg=="--requests" || arg=="--warmup" || arg=="--interval-us" || arg=="--capacity" || arg=="--budget-us") {
            if(++i==argc) throw std::invalid_argument("missing option value");
            int value=std::stoi(argv[i]);
            if(value<0) throw std::invalid_argument("negative option value");
            if(arg=="--seed") seed=static_cast<unsigned>(value);
            else if(arg=="--requests") n=value;
            else if(arg=="--warmup") warmup=value;
            else if(arg=="--interval-us") interval_us=value;
            else if(arg=="--capacity") capacity=value;
            else budget_us=value;
        } else trained.push_back(Mlp::load(arg));
    }
    if(capacity==0) capacity=n;
    if(n<2 || n>1000000 || warmup>100000 || interval_us<1 || interval_us>1000000 || capacity<1 || capacity>1000000 || budget_us<1)
        throw std::invalid_argument("invalid benchmark size or interval");
    using Scenario=std::tuple<std::size_t,bool,unsigned,int>;
    std::vector<Scenario> scenarios;
    for(std::size_t backend=0;backend<2+trained.size();++backend) for(bool burst:{true,false})
        for(auto size:{1u,4u,16u}) for(int policy=0;policy<3;++policy)
            if(size!=1 || policy==0) scenarios.emplace_back(backend,burst,size,policy);
    std::mt19937 rng(seed);
    std::shuffle(scenarios.begin(),scenarios.end(),rng);
    std::cout<<"backend,load,policy,max_batch,req_per_second,p50_ms,p95_ms,p99_ms,batches,seed,order,requests,warmup,nominal_rate,actual_arrival_rate,p999_ms,cpu_ms,completed,rejected,failed,budget_violations,capacity,budget_us,peak_rss_kib\n";
    std::size_t order=0;
    for(auto [backend,burst,size,policy]:scenarios) {
        const auto r=run(size,policy==1,backend==1,burst,policy==2,backend>=2?&trained[backend-2]:nullptr,n,warmup,interval_us,capacity,budget_us);
        std::cout<<std::fixed<<std::setprecision(3)
            <<(backend==0?"synthetic":backend==1?"mlp":std::string("trained_")+std::to_string(backend-2))<<','<<(burst?"burst":"steady")<<','
            <<(size==1?"immediate":policy==2?"learned":policy==1?"adaptive":"fixed")<<','<<size<<','<<r.throughput<<','
            <<r.p50<<','<<r.p95<<','<<r.p99<<','<<r.batches<<','<<seed<<','<<order++<<','<<n<<','<<warmup<<','
            <<(burst?0.:1e6/interval_us)<<','<<r.actual_arrival_rate<<','<<r.p999<<','<<r.cpu_ms<<','<<r.completed<<','<<r.rejected<<','<<r.failed<<','<<r.budget_violations<<','<<capacity<<','<<budget_us<<','<<r.peak_rss_kib<<'\n';
    }
}
