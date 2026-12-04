#include "fluxserve/batcher.hpp"
#include "fluxserve/mlp.hpp"
#include "fluxserve/registry.hpp"
#include <cassert>
#include <atomic>
using namespace fluxserve;
int main() {
    std::atomic<int> calls{};
    Batcher scheduler({4, 64, std::chrono::seconds(1)}, [&](const Batch& b){
        ++calls;
        auto out = b;
        for (auto& t : out) for (auto& v : t) v *= 2;
        return out;
    });
    std::vector<std::future<Tensor>> futures;
    for (int i=0;i<8;++i) futures.push_back(scheduler.submit({float(i)}));
    for (int i=0;i<8;++i) assert(futures[i].get()[0] == 2*i);
    assert(calls == 2);
    auto pending = scheduler.submit({3});
    scheduler.close();
    assert(pending.get()[0] == 6);
    try { scheduler.submit({}); assert(false); } catch (const std::runtime_error&) {}
    Batcher bad({1, 2, {}}, [](const Batch&)->Batch { throw std::runtime_error("failure"); });
    try { bad.submit({1}).get(); assert(false); } catch (const std::runtime_error&) {}
    Batcher wrong({1, 2, {}}, [](const Batch&){ return Batch{}; });
    try { wrong.submit({1}).get(); assert(false); } catch (const std::runtime_error&) {}
    assert(scheduler.metrics().completed == 9);
    assert(scheduler.metrics().rejected == 1);
    assert(bad.metrics().failed == 1);
    Mlp model(3, 8, 2);
    const Tensor x{1,2,3};
    auto expected = model({x})[0];
    Batcher neural({4, 10, std::chrono::microseconds(100), true}, model);
    assert(neural.submit(x).get() == expected);
    try { neural.submit({1}).get(); assert(false); } catch (const std::invalid_argument&) {}
    Predictor predictor;
    for(int i=0;i<100;++i) { predictor.observe(1,120); predictor.observe(8,260); }
    assert(std::abs(predictor.predict(4)-180)<1);
    assert(predictor.choose(8,201)==5);
    assert(predictor.choose(8,-1)==8);
    Registry registry;
    registry.add("mlp:v1",{4,16,std::chrono::microseconds(100),false,true},model);
    assert(registry.get("mlp:v1")->submit(x).get()==expected);
    try { registry.get("missing"); assert(false); } catch(const std::out_of_range&) {}
}
