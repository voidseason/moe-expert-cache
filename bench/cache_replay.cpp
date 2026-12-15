#include "moe_cache/types.h"

#include <unordered_map>

int main()
{
    const std::unordered_map<moe_cache::ExpertKey, int, moe_cache::ExpertHash> values{
        {{0, 1}, 1}, {{1, 1}, 2}};
    return values.at({0, 1}) == 1 && values.at({1, 1}) == 2 ? 0 : 1;
}
