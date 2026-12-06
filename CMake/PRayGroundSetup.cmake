# =============================================================================
# PRayGroundSetup.cmake
#
# Common toolchain setup shared by the PRayGround framework build and by
# applications that are built standalone against it (see PRayGroundConfig.cmake).
#
# Expects PRAYGROUND_DIR to point at the PRayGround source root.
# Finds CUDA / OptiX, decides OptiX-IR vs PTX generation and sets NVCC/NVRTC flags.
#
# When included from PRayGroundConfig.cmake (PRAYGROUND_CONSUMER is TRUE), the
# code-generation options are pre-seeded with the framework's values so that an
# application always generates the same kind of OptiX input the library loads.
# =============================================================================

if(NOT PRAYGROUND_DIR)
  message(FATAL_ERROR "PRAYGROUND_DIR must be set before including PRayGroundSetup.cmake")
endif()

# Set the C++ standard to C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# OptiX SDK path must be parent directory of the SDK folder
set(OptiX_PATH "" CACHE PATH "Path to the OptiX SDK")
if (NOT OptiX_PATH)
  message(FATAL_ERROR "Please specify the path to the OptiX SDK using -DOptiX_PATH")
endif()

set(CMAKE_MODULE_PATH "${OptiX_PATH}/SDK/CMake" ${CMAKE_MODULE_PATH})

option(BUILD_SHARED_LIBS "Build shared libraries" ON)

# Enable C++11. Needs to be done before the include of ConfigCompilerFlags.cmake below.
set(GCC_LIBSTDCPP11 ON)

# Include all CMake Macros.
include(Macros)
# Determine information about the compiler
include (CompilerInfo)
# Check for specific machine/compiler options.
include (ConfigCompilerFlags)

find_package(CUDA 11.0 REQUIRED)
mark_as_advanced(CLEAR CUDA_64_BIT_DEVICE_CODE)

set(OptiX_INSTALL_DIR "${OptiX_PATH}" CACHE PATH "Path to the OptiX SDK")
find_package(OptiX REQUIRED)

# NVRTC support
set(CUDA_NVRTC_ENABLED OFF CACHE BOOL "Use NVRTC for CUDA compilation at run-time (default OFF)")
set( CUDA_NVRTC_ENABLED OFF CACHE BOOL "Use NVRTC to compile OPTIXIR/PTX at run-time instead of NVCC at build-time" )
if( NOT ( NOT ( NOT CUDA_NVRTC_ENABLED ) ) EQUAL ( NOT ( NOT CUDA_NVRTC_ENABLED_INTERNAL ) ) )
  message( STATUS "Resetting OPTIXIR/PTX support" )
  unset( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT CACHE )
endif()
set( CUDA_NVRTC_ENABLED_INTERNAL ${CUDA_NVRTC_ENABLED} CACHE INTERNAL "Previous configured value (NVRTC)" FORCE )

if( CUDA_NVRTC_ENABLED )
  if( CUDA_VERSION VERSION_LESS 12.0 )
    if( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT )
      message( SEND_ERROR "CUDA_NVRTC_ENABLED is not compatible with PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT in CUDA versions less than 12.0" )
    else()
      option( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT "Enable support for generating OptiX-IR targetted input files" OFF )
    endif()
  else()
    option( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT "Enable support for generating OptiX-IR targetted input files" ON )
  endif()
else()
  if( CUDA_VERSION VERSION_LESS 11.7 )
    if( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT )
      message( SEND_ERROR "PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT is not supported in CUDA versions less than 11.7" )
    else()
      option( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT "Enable support for generating OptiX-IR targetted input files" OFF )
    endif()
  else()
    option( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT "Enable support for generating OptiX-IR targetted input files" ON )
  endif()
endif()

# CMake doesn't have an equality operator for boolean types (only integer and string). 
# By doing NOT NOT VAL, you can force the original value into 0
# or 1 and allow the EQUAL operator to function correctly.
if( NOT ( NOT ( NOT PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT ) ) EQUAL ( NOT ( NOT PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT_INTERNAL ) ) )
  message( STATUS "Unsetting values associated with OptiX code generation" )
  # This allows us to reset dependent options if you change it.
  unset( PRAYGROUND_INPUT_GENERATE_OPTIXIR CACHE )
  unset( PRAYGROUND_INPUT_GENERATE_PTX CACHE )
  unset( GENERATE_DEBUG_DEVICE_CODE CACHE )
endif()
set(PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT_INTERNAL ${PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT} CACHE INTERNAL "Previous configured value (OPTIXIR)" FORCE)

if( PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT )
  option( PRAYGROUND_INPUT_GENERATE_OPTIXIR "Generate Optix-IR OptiX shaders" ON )
  option( PRAYGROUND_INPUT_GENERATE_PTX "Generate PTX OptiX shaders" OFF )
else()
  option( PRAYGROUND_INPUT_GENERATE_OPTIXIR "Generate Optix-IR OptiX shaders" OFF )
  option( PRAYGROUND_INPUT_GENERATE_PTX "Generate PTX OptiX shaders" ON )
endif()

# Determine if we are going to use the static CRT on windows.
if(WIN32)
  option(RELEASE_USE_STATIC_CRT "Build using the static CRT library" ON)
endif()

mark_as_advanced(CLEAR CUDA_64_BIT_DEVICE_CODE)

set(CUDA_MIN_SM_TARGET sm_86 CACHE STRING "Minimum CUDA SM architecture to use for compilation.")

function(optix_add_cuda_flag_config config flag)
  string(TOUPPER "${config}" config)
  list(FIND CUDA_NVCC_FLAGS${config} ${flag} index)
  if(index EQUAL -1)
    list(APPEND CUDA_NVCC_FLAGS${config} ${flag})
    set(CUDA_NVCC_FLAGS${config} ${CUDA_NVCC_FLAGS${config}} CACHE STRING ${CUDA_NVCC_FLAGS_DESCRIPTION} FORCE)
  endif()
endfunction()

function(optix_add_cuda_flag flag)
  optix_add_cuda_flag_config( "" ${flag} )
endfunction()

# Add some useful default arguments to the NVCC and NVRTC flags.  This is an example of
# how we use PASSED_FIRST_CONFIGURE.  Once you have configured, this variable is TRUE
# and following block of code will not be executed leaving you free to edit the values
# as much as you wish from the GUI or from ccmake.
if( NOT PASSED_FIRST_CONFIGURE )
  set(CUDA_NVCC_FLAGS_DESCRIPTION "Semi-colon delimit multiple arguments.")
  string(REPLACE "sm_" "compute_" CUDA_MIN_SM_COMPUTE_TARGET ${CUDA_MIN_SM_TARGET})

  list(FIND CUDA_NVCC_FLAGS "-arch" index)
  message(STATUS "Index = ${index}")
  if(index EQUAL -1)
    list(APPEND CUDA_NVCC_FLAGS -arch ${CUDA_MIN_SM_TARGET})
    set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} CACHE STRING "Semi-colon delimit multiple arguments." FORCE)
  endif()

  optix_add_cuda_flag("--use_fast_math")
  optix_add_cuda_flag("-lineinfo")
  if( DEFINED CMAKE_CONFIGURATION_TYPES )
    foreach( config ${CMAKE_CONFIGURATION_TYPES} )
      if( ${config} STREQUAL "Debug" )
        optix_add_cuda_flag_config( _${config} "-G" )
        optix_add_cuda_flag_config( _${config} "-O0" )
      endif()
    endforeach()
  else()
    if( CMAKE_BUILD_TYPE STREQUAL "Debug" )
      optix_add_cuda_flag( "-G" )
      optix_add_cuda_flag( "-O0" )
    endif()
  endif()

  if( CUDA_VERSION VERSION_LESS "3.0" )
    optix_add_cuda_flag("--keep")
  endif()

  # Some CUDA 11.x toolkits erroneously complain about sm_50 being deprecated
  if(CUDA_VERSION VERSION_GREATER "11.0")
    optix_add_cuda_flag("-Wno-deprecated-gpu-targets")
  endif()

  # CUDA 11.x has issues with __int128_t in libcxx headers during device compilation
  # This define prevents instantiation of 128-bit integer types in device code
  # See: https://github.com/NVIDIA/cub/issues/286
  optix_add_cuda_flag("-D_LIBCUDACXX_HAS_NO_INT128")

  if(CUDA_USE_LOCAL_ENV)
    optix_add_cuda_flag("--use-local-env")
  endif()

  set(PRAYGROUND_NVRTC_CXX "-std=c++17")

  if( NOT DEFINED CMAKE_CONFIGURATION_TYPES )
    if( NOT CMAKE_BUILD_TYPE STREQUAL CMAKE_BUILD_TYPE_PREVIOUS )
      message( STATUS "Resetting CUDA_NVRTC_FLAGS" )
      unset( CUDA_NVRTC_FLAGS CACHE )
    endif()
    set( CMAKE_BUILD_TYPE_PREVIOUS ${CMAKE_BUILD_TYPE} CACHE INTERNAL "Previous configured value (CMAKE_BUILD_TYPE)" FORCE )

    set( configs "Debug" "Release" "RelWithDebInfo" "MinSizeRel" )
    foreach( config ${configs} )
      if( ${config} STREQUAL "Debug" )
        set( PRAYGROUND_NVRTC_DEBUG "-G" )
      else()
        set( PRAYGROUND_NVRTC_DEBUG "-lineinfo" )
      endif()

      string( TOUPPER ${config} config_upper )
      set( CUDA_NVRTC_FLAGS_${config_upper} ${PRAYGROUND_NVRTC_CXX} -arch ${CUDA_MIN_SM_COMPUTE_TARGET} ${PRAYGROUND_NVRTC_DEBUG} -use_fast_math -default-device -rdc true -D__x86_64 CACHE STRING "List of NVRTC options just for the PRAYGROUND" FORCE )

      if( "${config}" STREQUAL "${CMAKE_BUILD_TYPE}" )
        set( CUDA_NVRTC_FLAGS ${CUDA_NVRTC_FLAGS_${config_upper}} CACHE STRING "List of NVRTC options just for the PRAYGROUND" )
      endif()
    endforeach()
  else()
    set( CUDA_NVRTC_FLAGS ${PRAYGROUND_NVRTC_CXX} -arch ${CUDA_MIN_SM_COMPUTE_TARGET} -lineinfo -use_fast_math -default-device -rdc true -D__x86_64 CACHE STRING "List of NVRTC options just for the PRAYGROUND" FORCE )
    set( CUDA_NVRTC_FLAGS_DEBUG ${PRAYGROUND_NVRTC_CXX} -arch ${CUDA_MIN_SM_COMPUTE_TARGET} -G -use_fast_math -default-device -rdc true -D__x86_64 CACHE STRING "List of NVRTC options just for the PRAYGROUND" FORCE )
  endif()    
endif()

message(STATUS "CUDA_NVCC_FLAGS = ${CUDA_NVCC_FLAGS}")

mark_as_advanced(CUDA_NVRTC_FLAGS)

# This passes a preprocessor definition to cl.exe when processing CUDA code.
if(USING_WINDOWS_CL)
  list(APPEND CUDA_NVCC_FLAGS --compiler-options /D_USE_MATH_DEFINES)
endif()

# Select whether to use NVRTC or NVCC to generate PTX
if( NOT PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT AND PRAYGROUND_INPUT_GENERATE_OPTIXIR )
  message( SEND_ERROR "Must enable PRAYGROUND_INPUT_ENABLE_OPTIXIR_SUPPORT to enable PRAYGROUND_INPUT_GENERATE_OPTIXIR" )
endif()

# With policy CMP0091 NEW (cmake_minimum_required >= 3.15) the MSVC runtime flag is
# no longer part of CMAKE_<LANG>_FLAGS_<CONFIG>, so FindCUDA doesn't forward it and
# nvcc falls back to the static CRT (/MT). Pass the default DLL runtime (/MD, /MDd)
# explicitly so CUDA objects match the host code.
if(MSVC)
  cmake_policy(GET CMP0091 _pg_cmp0091)
  if(_pg_cmp0091 STREQUAL "NEW" AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    list(APPEND CUDA_NVCC_FLAGS_DEBUG -Xcompiler /MDd)
    list(APPEND CUDA_NVCC_FLAGS_RELEASE -Xcompiler /MD)
    list(APPEND CUDA_NVCC_FLAGS_RELWITHDEBINFO -Xcompiler /MD)
    list(APPEND CUDA_NVCC_FLAGS_MINSIZEREL -Xcompiler /MD)
  endif()
endif()

# Mark the first configure as done once the top-level directory has been processed.
# (Used above to seed default NVCC/NVRTC flags only once.)
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
  CALL set PASSED_FIRST_CONFIGURE ON CACHE INTERNAL "Already Configured once?")
