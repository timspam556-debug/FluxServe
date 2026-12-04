#pragma once
#include "predictor.hpp"
#include <chrono>
#include <atomic>
#include <algorithm>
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
    bool adaptive = false;
    bool learned = false;
    std::chrono::microseconds latency_budget{2000};
};

struct Metrics { std::size_t accepted, rejected, completed, failed, batches; };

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
    std::atomic<std::size_t> accepted_{}, rejected_{}, completed_{}, failed_{}, batches_{};
    Predictor predictor_;
    std::jthread worker_;

    void run() {
        for (;;) {
            std::vector<Request> requests;
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&]{ return closed_ || !queue_.empty(); });
                if (queue_.empty()) return;
                // Under light load, avoid waiting the full batching window.
                auto wait = config_.adaptive && queue_.size() == 1
                    ? config_.max_wait / 4 : config_.max_wait;
                if (config_.learned) {
                    auto slack = config_.latency_budget.count() - predictor_.predict(config_.max_batch);
                    wait = std::min(wait, std::chrono::microseconds(static_cast<long long>(std::max(0.,slack))));
                }
                auto deadline = queue_.front().arrived + wait;
                changed_.wait_until(lock, deadline, [&]{
                    return closed_ || queue_.size() >= config_.max_batch;
                });
                auto limit = std::min(queue_.size(), config_.max_batch);
                if (config_.learned) {
                    auto age = std::chrono::duration<double,std::micro>(Clock::now()-queue_.front().arrived).count();
                    limit = predictor_.choose(limit,config_.latency_budget.count()-age);
                }
                while (!queue_.empty() && requests.size() < limit) {
                    requests.push_back(std::move(queue_.front()));
                    queue_.pop_front();
                }
            }
            try {
                Batch input;
                for (auto& r : requests) input.push_back(std::move(r.input));
                ++batches_;
                auto started = Clock::now();
                auto output = execute_(input);
                predictor_.observe(input.size(), std::chrono::duration<double,std::micro>(Clock::now()-started).count());
                if (output.size() != requests.size())
                    throw std::runtime_error("backend returned wrong batch size");
                completed_ += output.size();
                for (std::size_t i = 0; i < output.size(); ++i)
                    requests[i].result.set_value(std::move(output[i]));
            } catch (...) {
                failed_ += requests.size();
                auto error = std::current_exception();
                for (auto& r : requests) r.result.set_exception(error);
            }
        }
    }
public:
    Batcher(Config config, std::function<Batch(const Batch&)> execute)
        : config_(config), execute_(std::move(execute)) {
        if (!config_.max_batch || !config_.capacity || config_.max_wait.count() < 0 || config_.latency_budget.count() <= 0 || !execute_)
            throw std::invalid_argument("invalid batcher configuration");
        worker_ = std::jthread([this]{ run(); });
    }
    Batcher(const Batcher&) = delete;
    Batcher& operator=(const Batcher&) = delete;
    ~Batcher() { close(); }
    std::future<Tensor> submit(Tensor input) {
        std::lock_guard lock(mutex_);
        if (closed_) { ++rejected_; throw std::runtime_error("scheduler closed"); }
        if (queue_.size() >= config_.capacity) { ++rejected_; throw std::runtime_error("queue full"); }
        Request r{std::move(input), {}, Clock::now()};
        auto future = r.result.get_future();
        queue_.push_back(std::move(r));
        ++accepted_;
        changed_.notify_one();
        return future;
    }
    Metrics metrics() const { return {accepted_, rejected_, completed_, failed_, batches_}; }
    void close() {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }
};
}
