#include "fluxserve/registry.hpp"
#include "fluxserve/mlp.hpp"
#include <iostream>
#include <sstream>
#include <iomanip>
// Line protocol: model followed by 64 floats; response is OK floats or ERR.
int main() {
    using namespace fluxserve;
    Registry registry;
    registry.add("mlp:v1",{16,256,std::chrono::microseconds(500),true,true},Mlp(64,128,16));
    std::cout<<std::setprecision(9);
    // Separate ordered response writer: input parsing does not wait for inference.
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::future<Tensor>> pending;
    bool eof=false;
    std::jthread writer([&]{
        for(;;) {
            std::future<Tensor> f;
            { std::unique_lock lock(mutex); cv.wait(lock,[&]{return eof||!pending.empty();});
              if(pending.empty()) return;
              f=std::move(pending.front()); pending.pop_front(); cv.notify_all(); }
            try { auto y=f.get(); std::cout<<"OK"; for(float v:y) std::cout<<' '<<v; std::cout<<std::endl; }
            catch(const std::exception& e) { std::cout<<"ERR "<<e.what()<<std::endl; }
        }
    });
    std::string line;
    while(std::getline(std::cin,line)) {
        std::future<Tensor> f;
        try {
            std::istringstream input(line); std::string name; input>>name;
            Tensor x; float v;
            while(input>>v) { if(!std::isfinite(v)||x.size()>=64) throw std::invalid_argument("invalid input"); x.push_back(v); }
            if(!input.eof()||x.size()!=64) throw std::invalid_argument("expected 64 floats");
            f=registry.get(name)->submit(std::move(x));
        } catch(...) { std::promise<Tensor> p; f=p.get_future(); p.set_exception(std::current_exception()); }
        { std::unique_lock lock(mutex); cv.wait(lock,[&]{return pending.size()<256;}); pending.push_back(std::move(f)); }
        cv.notify_one();
    }
    { std::lock_guard lock(mutex); eof=true; }
    cv.notify_all();
}
