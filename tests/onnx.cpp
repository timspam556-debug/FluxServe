#include "fluxserve/onnx.hpp"
#include <cassert>
int main(int argc,char** argv) {
    assert(argc==2);
    auto model=std::make_shared<fluxserve::OnnxModel>(argv[1]);
    fluxserve::Batcher b({4,16,std::chrono::microseconds(100)},[model](const auto& x){return (*model)(x);});
    auto a=b.submit({1,2}); auto c=b.submit({3,4}); b.close();
    assert(a.get()==fluxserve::Tensor({2,4}));
    assert(c.get()==fluxserve::Tensor({6,8}));
}
