# =============================================================================
# PRayGroundApp.cmake
#
# Helpers to declare PRayGround applications. Works both when an app is added
# from the framework's top-level CMakeLists.txt (in-tree) and when an app is
# configured on its own against a built framework via find_package(PRayGround).
#
# Expects (set by the framework root or by PRayGroundConfig.cmake):
#   PRAYGROUND_DIR            PRayGround source root
#   PRAYGROUND_INCLUDE_DIRS   include directories needed by host and device code
#   PRayGround::* targets     prayground, imgui, nanovdb, glad, glfw
#
# Usage:
#   prayground_add_app(<name>
#     main.cpp app.cpp app.h params.h
#     cuda/raygen.cu ...            # .cu files become OptiX-IR/PTX unless marked OBJ
#     [OPTIONS -rdc true ...])      # extra NVCC options
# =============================================================================

include_guard(GLOBAL)

# Helper macro to generate PTX from the CUDA files in prayground.
macro(OPTIX_prayground_compile_to_optix_input generated_files)
  if( NOT CUDA_NVRTC_ENABLED )
    if( PRAYGROUND_INPUT_GENERATE_OPTIXIR )
      message("prayground OPTIXIR")
      CUDA_WRAP_SRCS( prayground OPTIXIR generated_files2 ${ARGN} )
      list(APPEND ${generated_files} ${generated_files2})
    endif()
    if( PRAYGROUND_INPUT_GENERATE_PTX )
      message("prayground PTX")
      CUDA_WRAP_SRCS( prayground PTX generated_files3 ${ARGN} )
      list(APPEND ${generated_files} ${generated_files3})
    endif()
  endif()
  message("${generated_files} = ${${generated_files}}")
endmacro()

# These calls will group PTX and CUDA files into their own directories in the Visual
# Studio projects.
macro(OPTIX_add_source_groups)
  if( NOT CUDA_NVRTC_ENABLED )
    if( PRAYGROUND_INPUT_GENERATE_PTX )
      source_group("PTX Files"  REGULAR_EXPRESSION ".+\\.ptx$")
    endif()
    if( PRAYGROUND_INPUT_GENERATE_OPTIXIR )
      source_group("OptixIR Files"  REGULAR_EXPRESSION ".+\\.optixir$")
    endif()
  endif()
  source_group("CUDA Files" REGULAR_EXPRESSION ".+\\.cu$")
endmacro()

# Low-level executable helper (kept for backward compatibility).
# Prefer prayground_add_app(), which also sets APP_DIR / APP_NAME_DEFINE.
function(PRAYGROUND_add_executable target_name_base target_name_var)
  set( target_name ${target_name_base} )
  set( ${target_name_var} ${target_name} PARENT_SCOPE )

  OPTIX_add_source_groups()

  # FindCUDA reads the *directory* include list when invoking NVCC, so the
  # framework include directories must be visible at directory scope here.
  include_directories(${PRAYGROUND_INCLUDE_DIRS})

  CUDA_GET_SOURCES_AND_OPTIONS(source_files cmake_options options ${ARGN})
  list(APPEND options "-I${PRAYGROUND_DIR}/prayground/ext")

  # Isolate OBJ target files. NVCC should only process these files and leave PTX targets for NVRTC
  set(cu_obj_source_files)
  set(cu_optix_source_files)
  foreach(file ${source_files})
    get_source_file_property(_cuda_source_format ${file} CUDA_SOURCE_PROPERTY_FORMAT)
    if(${_cuda_source_format} MATCHES "OBJ")
      list(APPEND cu_obj_source_files ${file})
    else()
      list(APPEND cu_optix_source_files ${file})
    endif()
  endforeach()

  CUDA_WRAP_SRCS( ${target_name} OBJ generated_files ${cu_obj_source_files} ${cmake_options} OPTIONS ${options} )

  # Create the rules to build the PTX and/or OPTIX files.
  if( PRAYGROUND_INPUT_GENERATE_OPTIXIR )
    CUDA_WRAP_SRCS( ${target_name} OPTIXIR generated_files2 ${cu_optix_source_files} ${cmake_options} OPTIONS ${options} )
    list(APPEND generated_files ${generated_files2})
  endif()
  if( PRAYGROUND_INPUT_GENERATE_PTX AND NOT CUDA_NVRTC_ENABLED)
    CUDA_WRAP_SRCS( ${target_name} PTX generated_files3 ${cu_optix_source_files} ${cmake_options} OPTIONS ${options} )
    list(APPEND generated_files ${generated_files3})
  endif()

  add_executable(${target_name}
    ${source_files}
    ${generated_files}
    ${cmake_options}
    )

  target_include_directories(${target_name} PRIVATE
    ${PRAYGROUND_INCLUDE_DIRS}
    "${CMAKE_BINARY_DIR}/bin")

  target_link_libraries(${target_name}
    PRayGround::imgui
    PRayGround::nanovdb
    PRayGround::prayground
  )

  if (WIN32)
    target_compile_options(${target_name} PUBLIC "/source-charset:utf-8")
  endif()

  if( UNIX AND NOT APPLE )
    # Force using RPATH instead of RUNPATH on Debian
    target_link_libraries( ${target_name} "-Wl,--disable-new-dtags" )
  endif()

  if(USING_GNU_CXX)
    target_link_libraries( ${target_name} m ) # Explicitly link against math library (C samples don't do that by default)
  endif()
endfunction()

# Declare a PRayGround application.
function(prayground_add_app target)
  PRAYGROUND_add_executable(${target} _pg_target ${ARGN})

  target_compile_definitions(${target} PRIVATE
    APP_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    APP_NAME_DEFINE="${target}"
  )

  target_link_libraries(${target} ${CUDA_LIBRARIES})

  if(PRAYGROUND_CONSUMER)
    # Standalone app: copy the framework's runtime DLLs (glad, glfw, ...) next to the executable.
    if(WIN32)
      add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:${target}> $<TARGET_FILE_DIR:${target}>
        COMMAND_EXPAND_LISTS)
    endif()

    # Make the app the default startup project when it owns the solution.
    if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
      set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" PROPERTY VS_STARTUP_PROJECT ${target})
      set_target_properties(${target} PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
  endif()
endfunction()
