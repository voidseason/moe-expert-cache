cmake_minimum_required(VERSION 3.20)

project(moe_expert_cache LANGUAGES CXX)

# 不显式指定时默认 Release，避免删掉 build 目录后退回无优化的 -O0
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


add_executable(cache_replay bench/cache_replay.cpp)

add_library(moe_cache STATIC src/trace.cpp src/expert_cache.cpp)

target_include_directories(moe_cache PUBLIC include)
target_link_libraries(cache_replay PRIVATE moe_cache)

target_compile_options(moe_cache PRIVATE -Wall -Wextra)
target_compile_options(cache_replay PRIVATE -Wall -Wextra)