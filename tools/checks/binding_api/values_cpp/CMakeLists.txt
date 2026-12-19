# Builds values_cpp against an installed libKriging (binding-api.yml):
#   cmake -S tools/checks/binding_api/values_cpp -B build/values_cpp -DCMAKE_PREFIX_PATH=build/installed
# With a shared libKriging, run it with LD_LIBRARY_PATH=build/installed/lib: the installed
# libKriging.so has no RUNPATH to the libarmadillo installed next to it.
cmake_minimum_required(VERSION 3.13)
project(values_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(libKriging REQUIRED)
add_executable(values_cpp values_cpp.cpp)
target_link_libraries(values_cpp PRIVATE libKriging::Kriging)
