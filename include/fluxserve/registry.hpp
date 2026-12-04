#pragma once
#include "batcher.hpp"
#include <map>
#include <memory>
#include <string>
namespace fluxserve {
class Registry {
    std::mutex mutex_;
    std::map<std::string,std::shared_ptr<Batcher>> models_;
public:
    void add(std::string name,Config config,std::function<Batch(const Batch&)> backend) {
        auto model=std::make_shared<Batcher>(config,std::move(backend));
        std::lock_guard lock(mutex_);
        if(!models_.emplace(std::move(name),model).second) throw std::invalid_argument("duplicate model");
    }
    std::shared_ptr<Batcher> get(const std::string& name) {
        std::lock_guard lock(mutex_);
        auto it=models_.find(name);
        if(it==models_.end()) throw std::out_of_range("unknown model");
        return it->second;
    }
};
}
