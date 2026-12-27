cmake_minimum_required(VERSION 3.16)
project(metamaterials_firmware LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(test_hil_sim test_hil_sim.cpp)
target_include_directories(test_hil_sim PRIVATE include)
target_compile_options(test_hil_sim PRIVATE -O2 -Wall -Wextra)
