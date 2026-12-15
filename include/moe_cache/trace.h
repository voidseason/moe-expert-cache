#pragma once

#include "moe_cache/types.h"

#include <string>
#include <vector>

namespace moe_cache{
    std::vector<ExpertKey> read_trace(const std::string& filename);
}
