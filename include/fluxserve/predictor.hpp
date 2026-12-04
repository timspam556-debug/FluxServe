#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
namespace fluxserve {
// Online least squares with exponential forgetting; time in microseconds.
class Predictor {
    double sw_=0,sx_=0,sy_=0,sxx_=0,sxy_=0;
public:
    void observe(std::size_t n,double us) {
        constexpr double decay=.98;
        sw_=decay*sw_+1; sx_=decay*sx_+n; sy_=decay*sy_+us;
        sxx_=decay*sxx_+double(n)*n; sxy_=decay*sxy_+n*us;
    }
    double predict(std::size_t n) const {
        if(sw_==0) return 100+20*n;
        double d=sw_*sxx_-sx_*sx_;
        double slope=d>1e-8?std::max(0.,(sw_*sxy_-sx_*sy_)/d):sy_/sx_;
        double intercept=std::max(0.,(sy_-slope*sx_)/sw_);
        return std::max(1.,intercept+slope*n);
    }
    std::size_t choose(std::size_t available,double remaining) const {
        for(auto n=available;n>1;--n) if(predict(n)<=remaining) return n;
        // If the oldest request is already predicted late, maximize draining
        // instead of collapsing throughput by executing every request alone.
        return predict(1)>remaining ? available : 1;
    }
};
}
