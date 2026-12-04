#include "fluxserve/mlp.hpp"
#include <cassert>
int main(int argc,char** argv) {
    assert(argc==3);
    auto model=fluxserve::Mlp::load(argv[1]);
    std::ifstream f(argv[2]);
    for(int i=0;i<16;++i) {
        fluxserve::Tensor x(64), y(10);
        for(auto& v:x) assert(bool(f>>v));
        for(auto& v:y) assert(bool(f>>v));
        auto actual=model({x})[0];
        for(int j=0;j<10;++j) assert(std::abs(actual[j]-y[j])<1e-4);
    }
}
