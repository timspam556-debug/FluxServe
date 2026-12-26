#include "fluxserve/onnx.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) throw std::invalid_argument("model and golden path required");
    fluxserve::OnnxModel model(argv[1]);
    std::ifstream input(argv[2]);
    fluxserve::Batch samples, expected;
    for (int i=0;i<16;++i) {
        fluxserve::Tensor row(64), target(10);
        for (auto& f:row) if (!(input>>f)) throw std::runtime_error("invalid golden input");
        for (auto& f:target) if (!(input>>f)) throw std::runtime_error("invalid golden output");
        samples.push_back(std::move(row)); expected.push_back(std::move(target));
    }
    float extra{};
    if (input>>extra) throw std::runtime_error("unexpected golden data");
    auto compare = [](const fluxserve::Tensor& got,const fluxserve::Tensor& want) {
        if (got.size()!=want.size()) throw std::runtime_error("shape mismatch");
        double max_error=0;
        for(std::size_t j=0;j<want.size();++j) {
            const double error=std::abs(static_cast<double>(got[j])-want[j]);
            if(!std::isfinite(error)||error>1e-5+1e-5*std::abs(want[j])) throw std::runtime_error("logit mismatch");
            max_error=std::max(max_error,error);
        }
        return max_error;
    };
    double single=0,grouped=0;
    const auto batch=model(samples);
    if(batch.size()!=samples.size()) throw std::runtime_error("batch size mismatch");
    for(std::size_t i=0;i<samples.size();++i) {
        single=std::max(single,compare(model({samples[i]}).at(0),expected[i]));
        grouped=std::max(grouped,compare(batch[i],expected[i]));
    }
    std::cout<<"samples=16 single_max_abs="<<single<<" grouped_max_abs="<<grouped<<'\n';
}
