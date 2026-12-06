cmake_minimum_required(VERSION 3.21)
project(motion_blur C CXX)

# Standalone build: use the framework built in <PRayGround>/build
# (override with -DPRAYGROUND_ROOT=... or -DPRayGround_DIR=<build dir>).
if(NOT TARGET PRayGround::prayground)
  set(PRAYGROUND_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "PRayGround source root")
  find_package(PRayGround REQUIRED CONFIG PATHS "${PRAYGROUND_ROOT}/build")
endif()

prayground_add_app(motion_blur
    main.cpp 
    app.cpp 
    app.h
    params.h
    cuda/hitgroups.cu
    cuda/miss.cu
    cuda/raygen.cu
    cuda/textures.cu
    cuda/util.cuh
    kernels.cu
    OPTIONS -rdc true
)
