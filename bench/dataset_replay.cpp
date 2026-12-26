#include "bench_args.h"
#include "moe_cache/expert_cache.h"
#include "moe_cache/trace.h"
#include <iostream>
#include <string>

// 每行输入一个轨迹路径。只读一次文件，按参数顺序依次测试各个容量。
int main(int argc, char** argv) try
{
    if (argc < 2) return 1;
    std::string path;
    while (std::getline(std::cin, path)) {
        const auto trace = moe_cache::read_trace(path);
        for (int i = 1; i < argc; ++i) {
            const auto slots = positive_arg(argv[i], "slots");
            for (auto policy : {moe_cache::Policy::none, moe_cache::Policy::lru, moe_cache::Policy::lfu}) {
                // 每个实验都使用新的空缓存，不继承其他请求的状态。
                moe_cache::ExpertCache cache(slots, policy);
                moe_cache::Stats stats{};
                for (const auto& key : trace) stats.record(cache.access(key));
                std::cout << moe_cache::policy_name(policy) << ',' << slots << ',' << trace.size()
                          << ',' << stats.hits << ',' << stats.misses << ',' << stats.evictions
                          << ',' << stats.hit_rate() << '\n';
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
