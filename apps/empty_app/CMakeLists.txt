cmake_minimum_required(VERSION 3.21)
project(empty_app C CXX)

# Standalone build: use the framework built in <PRayGround>/build
# (override with -DPRAYGROUND_ROOT=... or -DPRayGround_DIR=<build dir>).
if(NOT TARGET PRayGround::prayground)
  set(PRAYGROUND_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "PRayGround source root")
  find_package(PRayGround REQUIRED CONFIG PATHS "${PRAYGROUND_ROOT}/build")
endif()

prayground_add_app(empty_app
    main.cpp
    app.cpp
    app.h
    # Add OptiX programs here, e.g. kernels.cu, and pass "OPTIONS -rdc true"
)
