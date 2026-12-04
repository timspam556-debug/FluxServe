#pragma once
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fluxserve {
using Tensor = std::vector<float>;
using Batch = std::vector<Tensor>;
using Clock = std::chrono::steady_clock;

struct Config {
    std::size_t max_batch = 8;
    std::size_t capacity = 256;
    std::chrono::microseconds max_wait{1000};
};

class Batcher {
    struct Request {
        Tensor input;
        std::promise<Tensor> result;
        Clock::time_point arrived;
    };
    Config config_;
    std::function<Batch(const Batch&)> execute_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Request> queue_;
    bool closed_ = false;
    std::jthread worker_;

    void run() {
        for (;;) {
            std::vector<Request> requests;
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&]{ return closed_ || !queue_.empty(); });
                if (queue_.empty()) return;
                auto deadline = queue_.front().arrived + config_.max_wait;
                changed_.wait_until(lock, deadline, [&]{
                    return closed_ || queue_.size() >= config_.max_batch;
                });
                while (!queue_.empty() && requests.size() < config_.max_batch) {
                    requests.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
            }
            try {
                Batch input;
                for (auto& r : requests) input.push_back(std::move(r.input));
                auto output = execute_(input);
                if (output.size() != requests.size())
                    throw std::runtime_error("backend returned wrong batch size");
                for (std::size_t i = 0; i < output.size(); ++i)
                    requests[i].result.set_value(std::move(output[i]));
            } catch (...) {
                auto error = std::current_exception();
                for (auto& r : requests) r.result.set_exception(error);
            }
        }
    }
public:
    Batcher(Config config, std::function<Batch(const Batch&)> execute)
        : config_(config), execute_(std::move(execute)) {
        if (!config_.max_batch || !config_.capacity || config_.max_wait.count() < 0 || !execute_)
            throw std::invalid_argument("invalid batcher configuration");
        worker_ = std::jthread([this]{ run(); });
    }
    Batcher(const Batcher&) = delete;
    Batcher& operator=(const Batcher&) = delete;
    ~Batcher() { close(); }
    std::future<Tensor> submit(Tensor input) {
        std::lock_guard lock(mutex_);
        if (closed_) throw std::runtime_error("scheduler closed");
        if (queue_.size() >= config_.capacity) throw std::runtime_error("queue full");
        Request r{std::move(input), {}, Clock::now()};
        auto future = r.result.get_future();
        queue_.push_back(std::move(r));
        changed_.notify_one();
        return future;
    }
    void close() {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }
};
}
