cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

set(PROJECT_NAME "PRayGround")
project(${PROJECT_NAME} VERSION 0.0.1)

set(PRAYGROUND_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

# Toolchain setup shared with standalone apps (OptiX / CUDA / NVCC & NVRTC flags).
include(CMake/PRayGroundSetup.cmake)

option(PRAYGROUND_BUILD_EXAMPLES "Build the example apps together with the framework" ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(PRAYGROUND_PTX_DIR "${CMAKE_BINARY_DIR}/bin")

set(CUDA_GENERATED_OUTPUT_DIR ${PRAYGROUND_PTX_DIR})

if (WIN32)
    string(REPLACE "/" "\\\\" PRAYGROUND_PTX_DIR ${PRAYGROUND_PTX_DIR})
endif()

set(PRAYGROUND_EXTERNAL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/prayground/ext")

# NVRTC include paths relative to the prayground path
set(PRAYGROUND_RELATIVE_INCLUDE_DIRS "\\
  \"prayground\", \\
  \"${PRAYGROUND_EXTERNAL_DIR}\", \\
  \"${CMAKE_CURRENT_SOURCE_DIR}\", ")

# NVRTC absolute include paths to the headers 
set(PRAYGROUND_ABSOLUTE_INCLUDE_DIRS "\\
  \"${OptiX_INCLUDE}\", \\
  \"${CUDA_INCLUDE_DIRS}\", ")

# Build a null-terminated option list for NVRTC
set( config_suffixes "_RELEASE" "_DEBUG" )
foreach( config_suffix ${config_suffixes} )
  # CMake doesn't allow empty strings in lists, so use a dummy suffix
  if( ${config_suffix} STREQUAL "_RELEASE" )
    set( config_suffix "" )
  endif()
  set(CUDA_NVRTC_OPTIONS${config_suffix})
  foreach(flag ${CUDA_NVRTC_FLAGS${config_suffix}})
    set(CUDA_NVRTC_OPTIONS${config_suffix} "${CUDA_NVRTC_OPTIONS${config_suffix}} \\\n  \"${flag}\",")
  endforeach()
  set(CUDA_NVRTC_OPTIONS${config_suffix} "${CUDA_NVRTC_OPTIONS${config_suffix}}")
endforeach()

configure_file(prayground_config.h.in prayground_config.h @ONLY)

set(PRAYGROUND_INCLUDE_DIRS
  "${PRAYGROUND_DIR}"
  "${PRAYGROUND_EXTERNAL_DIR}"
  "${CMAKE_BINARY_DIR}"            # prayground_config.h
  "${CMAKE_BINARY_DIR}/include"
  ${CUDA_INCLUDE_DIRS}
  "${OptiX_INCLUDE}"
)
# Directory-wide includes (FindCUDA reads these when it runs NVCC)
include_directories(
  "${PRAYGROUND_DIR}"
  "${CMAKE_BINARY_DIR}"
  "${CMAKE_BINARY_DIR}/include"
  ${CUDA_INCLUDE_DIRS}
  "${OptiX_INCLUDE}"
)

# prayground_add_app() and friends
include(CMake/PRayGroundApp.cmake)

# External libraries
add_subdirectory(prayground/ext)

# PRayGround backend library
add_subdirectory(prayground)

# Namespaced names, identical to the imported targets standalone apps get.
foreach(_pg_target prayground imgui nanovdb glad glfw)
  add_library(PRayGround::${_pg_target} ALIAS ${_pg_target})
endforeach()

################################################################
# Package for standalone apps
#
# Generates <build>/PRayGroundConfig.cmake so that any app directory can be
# configured on its own with find_package(PRayGround), openFrameworks-style.
################################################################
export(TARGETS prayground imgui nanovdb glad glfw
  NAMESPACE PRayGround::
  FILE "${CMAKE_BINARY_DIR}/PRayGroundTargets.cmake")
configure_file(CMake/PRayGroundConfig.cmake.in
  "${CMAKE_BINARY_DIR}/PRayGroundConfig.cmake" @ONLY)

################################################################
# Example apps
#
# Each example can also be built standalone, e.g.
#   cmake -S examples/pathtracing -B examples/pathtracing/build
################################################################
if(PRAYGROUND_BUILD_EXAMPLES)
  # Comment out the examples you don't need.
  add_subdirectory(examples/single_gas)
  add_subdirectory(examples/dynamic_update)
  add_subdirectory(examples/motion_blur)
  add_subdirectory(examples/pathtracing)
  add_subdirectory(examples/objscene)
  add_subdirectory(examples/rayTracingNextWeek)
  add_subdirectory(examples/rayTracingRestOfYourLife)
  add_subdirectory(examples/denoiser)
  add_subdirectory(examples/thumbnail)
  add_subdirectory(examples/spectrum)
  add_subdirectory(examples/pgVolume)
  add_subdirectory(examples/curves)
  add_subdirectory(examples/opacityMicromap)
  add_subdirectory(examples/fluidSimulation)
endif()

################################################################
# Applications
#
# Apps created with CMake/GenerateApp.cmake are standalone projects and
# normally do not need to be listed here; adding them is still possible.
################################################################
# add_subdirectory(apps/empty_app)

################################################################
# Unit test
################################################################
# add_subdirectory(tests/math)
# add_subdirectory(tests/core)
# add_subdirectory(tests/thrust)
# add_subdirectory(tests/primitives)
