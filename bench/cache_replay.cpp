#include "bench_args.h"
#include "moe_cache/expert_cache.h"
#include "moe_cache/trace.h"

#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <string_view>

int main(int argc, char *argv[])
{
    // 运行参数必须是程序路径、轨迹文件路径、槽位数（显存能放下的专家权重块的数量），
    // 第三个参数是可选的策略名。
    if (argc < 3 || argc > 4)
    {
        std::cerr << "Usage: cache_replay TRACE.csv SLOTS [none|lru|lfu|all]\n";
        return 1;
    }

    try
    {
        const auto trace = moe_cache::read_trace(argv[1]);
        const auto slots = positive_arg(argv[2], "SLOTS");

        // 不给策略或给 all 时，三种策略各跑一遍，方便直接对比。
        const std::array<moe_cache::Policy, 3> all{
            moe_cache::Policy::none, moe_cache::Policy::lru, moe_cache::Policy::lfu};
        const bool run_all = argc == 3 || std::string_view{argv[3]} == "all";
        const moe_cache::Policy single = run_all ? moe_cache::Policy::none : moe_cache::parse_policy(argv[3]);

        std::cout << "policy,slots,accesses,hits,misses,evictions,hit_rate\n";
        for (std::size_t i = 0; i < (run_all ? all.size() : 1); ++i)
        {
            const auto policy = run_all ? all[i] : single;
            moe_cache::ExpertCache cache(slots, policy);
            moe_cache::Stats stats;
            for (const auto &key : trace)
            {
                stats.record(cache.access(key));
            }
            std::cout << moe_cache::policy_name(policy) << ',' << slots << ',' << trace.size() << ','
                      << stats.hits << ',' << stats.misses << ',' << stats.evictions << ','
                      << stats.hit_rate() << '\n';
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "cache_replay: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
