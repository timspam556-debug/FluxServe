#pragma once
#include "batcher.hpp"
#include <cmath>
#include <random>
#include <fstream>
#include <string>

namespace fluxserve {
// Deterministic two-layer dense neural network, useful as a dependency-free
// CPU inference baseline. Weights are initialized, not trained.
class Mlp {
    std::size_t in_, hidden_, out_;
    Tensor w1_, w2_, b1_, b2_;
public:
    Mlp(std::size_t in, std::size_t hidden, std::size_t out, unsigned seed=42)
        : in_(in), hidden_(hidden), out_(out), w1_(in*hidden), w2_(hidden*out), b1_(hidden), b2_(out) {
        if (!in || !hidden || !out) throw std::invalid_argument("empty layer");
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (auto& w : w1_) w = dist(rng);
        for (auto& w : w2_) w = dist(rng);
    }
    static Mlp load(const std::string& path) {
        std::ifstream f(path);
        std::size_t in=0,h=0,out=0;
        if(!(f>>in>>h>>out)||in!=64||h==0||h>1024||out!=10)
            throw std::runtime_error("invalid weights header");
        Mlp m(in,h,out);
        for(auto* values:{&m.w1_,&m.b1_,&m.w2_,&m.b2_})
            for(auto& v:*values) if(!(f>>v)||!std::isfinite(v)) throw std::runtime_error("invalid weights");
        return m;
    }
    Batch operator()(const Batch& batch) const {
        Batch result;
        result.reserve(batch.size());
        for (const auto& x : batch) {
            if (x.size() != in_) throw std::invalid_argument("wrong input width");
            Tensor h=b1_, y=b2_;
            for (std::size_t i=0;i<in_;++i)
                for (std::size_t j=0;j<hidden_;++j)
                    h[j] += x[i]*w1_[i*hidden_+j];
            for (auto& v : h) v = std::max(0.0f,v);
            for (std::size_t i=0;i<hidden_;++i)
                for (std::size_t j=0;j<out_;++j)
                    y[j] += h[i]*w2_[i*out_+j];
            result.push_back(std::move(y));
        }
        return result;
    }
};
}
