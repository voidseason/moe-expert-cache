cmake_minimum_required(VERSION 3.20)

project(moe_expert_cache LANGUAGES CXX)

# 不显式指定时默认 Release，避免删掉 build 目录后退回无优化的 -O0
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(MOE_CACHE_WITH_CUDA "Build CUDA targets" OFF)
if(MOE_CACHE_WITH_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_executable(transfer_bench bench/transfer_bench.cu)
    target_link_libraries(transfer_bench PRIVATE moe_cache) 
    add_library(moe_cuda STATIC src/async_loader.cu)
    target_link_libraries(moe_cuda PUBLIC moe_cache)
    add_executable(pipeline_bench bench/pipeline_bench.cu)
    target_link_libraries(pipeline_bench PRIVATE moe_cuda)
endif()

add_executable(cache_replay bench/cache_replay.cpp)


add_library(moe_cache STATIC src/trace.cpp src/expert_cache.cpp)


target_include_directories(moe_cache PUBLIC include)
target_link_libraries(cache_replay PRIVATE moe_cache)


target_compile_options(moe_cache PRIVATE -Wall -Wextra)
target_compile_options(cache_replay PRIVATE -Wall -Wextra)