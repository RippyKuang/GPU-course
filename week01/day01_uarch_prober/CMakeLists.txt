cmake_minimum_required(VERSION 3.20)
# Target Ada (RTX 4060 sm_89) and Ampere (RTX 3090 sm_86) for dual-GPU comparison
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 86)
endif()

project(day01_uarch_prober LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(day01_common INTERFACE)
target_include_directories(day01_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(day01_common INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -Xcompiler=-Wall,-Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(device_inspector src/device_inspector.cu)
target_link_libraries(device_inspector PRIVATE day01_common CUDA::cudart)

add_executable(ex01_3d_oracle src/ex01_3d_oracle.cu)
target_link_libraries(ex01_3d_oracle PRIVATE day01_common CUDA::cudart)

add_executable(uarch_prober src/uarch_prober.cu)
target_link_libraries(uarch_prober PRIVATE day01_common CUDA::cudart)
