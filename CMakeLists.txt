cmake_minimum_required(VERSION 3.20)
project(llm_kernels LANGUAGES CXX)

option(BUILD_CUDA "Build CUDA kernels" ON)

# use c++20 everywhere without compiler extensions
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# cpu reference library, always built so local mac dev works without a gpu
add_library(llm_kernels_cpu STATIC
    src/cpu/cpu_reference.cpp
)

target_include_directories(llm_kernels_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# basic warnings, nothing too strict
if(NOT MSVC)
    target_compile_options(llm_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

# enable ctest and build the cpu reference tests
enable_testing()

add_executable(test_cpu_reference
    tests/test_main.cpp
    tests/test_cpu_reference.cpp
)

target_link_libraries(test_cpu_reference PRIVATE llm_kernels_cpu)

if(NOT MSVC)
    target_compile_options(test_cpu_reference PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME cpu_reference COMMAND test_cpu_reference)

# cuda setup for remote nvidia builds
if(BUILD_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # target ampere and ada gpus (sm80+) by default
        set(CMAKE_CUDA_ARCHITECTURES 80 86 89)
    endif()

    # todo: wire up llm_kernels_cuda, test_cuda_kernels, and main_bench in milestones 1-5
endif()
