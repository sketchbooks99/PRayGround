cmake_minimum_required(VERSION 3.21)
project(rayTracingNextWeek C CXX)

# Standalone build: use the framework built in <PRayGround>/build
# (override with -DPRAYGROUND_ROOT=... or -DPRayGround_DIR=<build dir>).
if(NOT TARGET PRayGround::prayground)
  set(PRAYGROUND_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "PRayGround source root")
  find_package(PRayGround REQUIRED CONFIG PATHS "${PRAYGROUND_ROOT}/build")
endif()

prayground_add_app(rayTracingNextWeek
    main.cpp 
    app.cpp 
    app.h
    box_medium.h
    box_medium.cpp
    sphere_medium.h
    sphere_medium.cpp
    params.h
    kernels.cu
    OPTIONS -rdc true
)
