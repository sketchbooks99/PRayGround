# =============================================================================
# GenerateApp.cmake  --  create a new standalone PRayGround app from apps/empty_app
#
#   cmake -DAPP=apps/myApp -P CMake/GenerateApp.cmake
#   cmake -DAPP=D:/work/myApp -P <PRayGround>/CMake/GenerateApp.cmake
#
# APP may be relative to the current directory or absolute, inside or outside
# the PRayGround tree. The generated CMakeLists.txt points back to PRayGround
# with a relative path, so the app builds with:
#
#   cmake -S <app> -B <app>/build
#   cmake --build <app>/build --config Release
# =============================================================================

cmake_minimum_required(VERSION 3.21)

if(NOT APP)
  message(FATAL_ERROR "Usage: cmake -DAPP=<path/to/appName> -P CMake/GenerateApp.cmake")
endif()

get_filename_component(PRAYGROUND_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(template_dir "${PRAYGROUND_ROOT}/apps/empty_app")

# Relative paths are resolved against the directory cmake was run from.
get_filename_component(app_dir "${APP}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
get_filename_component(app_name "${app_dir}" NAME)

if(NOT app_name MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR "App name '${app_name}' must be a valid identifier ([A-Za-z_][A-Za-z0-9_]*).")
endif()
if(EXISTS "${app_dir}")
  message(FATAL_ERROR "Directory '${app_dir}' already exists.")
endif()

# Copy the template sources (everything except CMakeLists.txt and build output).
file(GLOB template_files LIST_DIRECTORIES false "${template_dir}/*")
file(MAKE_DIRECTORY "${app_dir}")
foreach(f ${template_files})
  get_filename_component(fname "${f}" NAME)
  if(NOT fname STREQUAL "CMakeLists.txt")
    file(COPY "${f}" DESTINATION "${app_dir}")
  endif()
endforeach()

# CMakeLists.txt: rename the target and point PRAYGROUND_ROOT at this checkout.
file(READ "${template_dir}/CMakeLists.txt" cmake_text)
file(RELATIVE_PATH root_rel "${app_dir}" "${PRAYGROUND_ROOT}")
if(IS_ABSOLUTE "${root_rel}" OR root_rel STREQUAL "")
  set(root_expr "${PRAYGROUND_ROOT}")                      # different drive, etc.
else()
  set(root_expr "\${CMAKE_CURRENT_SOURCE_DIR}/${root_rel}")
endif()
string(REPLACE "\${CMAKE_CURRENT_SOURCE_DIR}/../.." "${root_expr}" cmake_text "${cmake_text}")
string(REPLACE "empty_app" "${app_name}" cmake_text "${cmake_text}")
file(WRITE "${app_dir}/CMakeLists.txt" "${cmake_text}")

message(STATUS "Created PRayGround app '${app_name}' in ${app_dir}")
message(STATUS "Build it with:")
message(STATUS "  cmake -S \"${app_dir}\" -B \"${app_dir}/build\"")
message(STATUS "  cmake --build \"${app_dir}/build\" --config Release")
if(NOT EXISTS "${PRAYGROUND_ROOT}/build/PRayGroundConfig.cmake")
  message(STATUS "Note: build the framework first (cmake -S \"${PRAYGROUND_ROOT}\" -B \"${PRAYGROUND_ROOT}/build\" -DOptiX_PATH=...).")
endif()
