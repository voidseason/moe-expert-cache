#include "bench_args.h"
#include "moe_cache/trace.h"

#include <exception>
#include <iostream>

int main(int argc, char* argv[])
{
    if (argc != 3)
    {
        std::cerr << "Usage: cache_replay TRACE.csv SLOTS\n";
        return 1;
    }
    try
    {
        const auto trace = moe_cache::read_trace(argv[1]);
        const auto slots = positive_arg(argv[2], "SLOTS");
        std::cout << "accesses,slots\n" << trace.size() << ',' << slots << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "cache_replay: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
