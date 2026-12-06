Languages | English | [日本語](README_ja.md)

# PRayGround

PRayGround is a C++/CUDA library with OptiX 7 that provides you with an easy and scalable environment to have fun a interactive ray tracing on GPU. This includes wrapper libraries of OptiX 7 API, easy management system of device side data pointer in per-instance (shape, material, textures, bitmap...) basis, intuitive setup and looping functions, and easy build system via CMake that enables you to launch tons of rays by just modifying `App.h/cpp, main.cpp` and adding your ray tracing code.

This project still remain a huge room to improve its readability, performance, and scalability. I'd appreciate it if you advise me any things!

![output.png](examples/thumbnail/thumbnail.jpg)
1920 x 1080, 100000spp, 592.9s on NVIDIA RTX 3090

# :computer: Requirements
Before building the project, please be sure to check requirements and your environment, especially if the your version of the C++ compiler supports C++20.

- CUDA Toolkit (Tested : 12.5)
- C++ compiler which supports C++20 
    - Linux (Tested : g++ 13.4.0)
    - Windows (Tested : Visual Studio 2022, version 17.14.19) 
- OptiX 8.0
- CMake 3.21 minimum (Tested : cmake 3.31.9)

**Note on CUDA 11.x and __int128_t:** CUDA 11.x's libcxx has a known issue where 128-bit integer types are instantiated in device code, causing compilation errors. The CMakeLists.txt automatically adds the `-D_LIBCUDACXX_HAS_NO_INT128` compiler flag to suppress this issue. This is compatible with both OptiX 7.x and 8.x.

# :inbox_tray: Cloning
```
git clone https://github.com/sketchbooks99/PRayGround.git
cd PRayGround
git submodule update --init --recursive 
```

# :hammer: How to build
## Linux
Before a compilation, please be sure to export two environment variables `CC` and `CXX`. We recommend you to add them to your `~/.bashrc` file as follows so that they are automatically exported when a terminal is launched.
```
export CC=gcc-13
export CXX=g++-13
```
Next, you can build with following command. Please be sure to set `OptiX_INCLUDE` in terminal command of ccmake or in the launched prompt.
```
cd <path/to/PRayGround>
mkdir build
cd build

# Example: ccmake .. -DOptiX_PATH=/opt/OptiX-8.0.0
ccmake .. -DOptiX_PATH=<path/to/OptiX>
or 
ccmake .. # and set OptiX_INCLUDE to the path of OptiX library include.
# You can generate a makefile with a standard step of CMake ( [C] Configure -> [G] Generate ).

make
```

After compiling got through, the execution file will be created in the `build/bin` directory. 
```
cd bin
./<app-name>
```

## Windows
On Windows, a recent version of **Visual Studio 2022** which supports C++20 features is required.

For configuring sources, please use [cmake-gui](https://cmake.org/download/) to generate the solution files.

Building steps are as follows.

1. Start up cmake-gui.

2. Set the `<path/to/PRayGround>` for the source code location ( **Where is the source code** ). 

3. Set the `<path/to/PRayGround>/build` for the binary location ( **Where to build the binaries** ).

4. Press `Configure` button at the bottom of the window. When a window popped up, be careful with the settings for the platform to build. You must select **Visual Studio 17 2022** as the generator to use the recent features of C++, and specify the **x64** for the generator platform because OptiX only supports 64-bit builds.

5. Press `Finish` button and configuration will start. At the configuration, please be sure to set `OptiX_PATH`. On Windows, OptiX may be located in `C:ProgramData\NVIDIA Corporation\OptiX SDK <your version>`.

6. When configulation finished, press `Generate`.

7. Open the `PRayGround.sln` solution file in the build directory.

8. Execute `Build Solution` in the IDE. When compilation is succeeded, the execution file will be created in the `build/bin/Debug or Release` directory. You also can run the ray tracer by setting the `<app-name>` project as start up project.

## Mac
Not supported.

# :bulb: Create new application
Like openFrameworks, every app is its own CMake project. The framework is built once in `PRayGround/build`, and each app is configured and built on its own against it, so you don't need to edit `PRayGround/CMakeLists.txt` to add an app.

1. Build the framework once (see [How to build](#hammer-how-to-build)). This also generates `build/PRayGroundConfig.cmake`. Build every configuration your apps will use (e.g. both Debug and Release). If you don't need the examples, configure with `-DPRAYGROUND_BUILD_EXAMPLES=OFF`.

2. Generate a new app from `apps/empty_app`. The app can live inside or outside the PRayGround tree.
```
# Any platform
cmake -DAPP=apps/myApp -P CMake/GenerateApp.cmake
# Windows (PowerShell)
.\appGenerator.ps1 apps\myApp
# Linux / Git Bash
./appGenerator.sh apps/myApp
```

3. Configure and build the app in its own build directory.
```
cmake -S apps/myApp -B apps/myApp/build      # On Windows, opens apps/myApp/build/myApp.sln
cmake --build apps/myApp/build --config Release
```
The executable goes to `apps/myApp/build/bin/(<Config>/)`, and the framework's DLLs are copied next to it.

### Helper scripts
`appBuild` does all of the above in one go: it builds the framework incrementally (configuring it first if needed), configures the app if needed, builds it, and optionally runs it. `appGenerator` can call it right after creating an app.
```
# Windows (PowerShell)
.\appGenerator.ps1 apps\myApp -Build -Run        # create, build and run
.\appBuild.ps1 apps\myApp                        # build (Release)
.\appBuild.ps1 apps\myApp -Config Debug -Run     # build Debug and run
.\appBuild.ps1 examples\pathtracing -Run         # examples work too
.\appBuild.ps1 apps\myApp -Open                  # open the Visual Studio solution

# Linux / Git Bash
./appGenerator.sh apps/myApp --build --run
./appBuild.sh apps/myApp --config Debug --run
./appBuild.sh apps/myApp --open                 # Git Bash: open the Visual Studio solution
```
If the framework has not been configured yet, pass the OptiX SDK path (`-OptiXPath` / `--optix`) or set the `OptiX_PATH` environment variable. Other options: `-Clean`/`--clean` (reconfigure the app from scratch), `-SkipFramework`/`--skip-framework`, `-FrameworkBuildDir`/`--framework-build` (or the `PRAYGROUND_BUILD_DIR` environment variable).


An app's `CMakeLists.txt` looks like this. `.cu` files are compiled to OptiX-IR/PTX automatically.
```cmake
cmake_minimum_required(VERSION 3.21)
project(myApp C CXX)

if(NOT TARGET PRayGround::prayground)
  set(PRAYGROUND_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "PRayGround source root")
  find_package(PRayGround REQUIRED CONFIG PATHS "${PRAYGROUND_ROOT}/build")
endif()

prayground_add_app(myApp
    main.cpp
    app.cpp
    app.h
    kernels.cu
    OPTIONS -rdc true
)
```
To use a framework build somewhere else, pass `-DPRayGround_DIR=<path/to/PRayGround/build>`. The examples in `examples/` follow the same layout, so each one can also be built on its own, e.g. `cmake -S examples/pathtracing -B examples/pathtracing/build`. You can still add an app to the framework solution with `add_subdirectory(apps/myApp)` in `PRayGround/CMakeLists.txt`.

# External libraries
- [glad](https://github.com/Dav1dde/glad) (MIT license) ... For OpenGL features
- [GLFW](https://github.com/glfw/glfw) (Zlib license) ... For OpenGL
- [hapPLY](https://github.com/nmwsharp/happly) (MIT license) ... For loading PLY mesh
- [Dear ImGui](https://github.com/ocornut/imgui) (MIT license)... For easy GUI usage
- [stb](https://github.com/nothings/stb) (MIT license)... To read/write image of PNG, JPG format
- [tinyexr](https://github.com/syoyo/tinyexr/) ... To read/write image of OpenEXR format
- [tinyobjloader](https://github.com/tinyobjloader/tinyobjloader) (MIT and ISC license) ... For loading OBJ mesh

# :art: Examples

> **Warning**  
> The 3D models and textures used in the examples are not contained in this repository.

## [Single GAS](examples/single_gas/)
Scene with single geometry acceleration structure

![](examples/single_gas/single_gas.gif)

## [Path tracing](examples/pathtracing)
Scene rendered by path tracinig. This example also visualizes depth, normal, and albedo buffers.

![](examples/pathtracing/screenshot.png)

## [Obj scene](examples/objscene/)
Example to load .obj file.

![](examples/objscene/objscene.jpg)

## Ray Tracing in One Weekend Series
Examples to reproduce [Ray Tracing in One Weekend Series](https://raytracing.github.io/) by PRayGround

|[The Next Weekend](examples/rayTracingNextWeek/) | [The Rest Of Your Life](examples/rayTracingRestOfYourLife/) |
| - | - |
| <img src=examples/rayTracingNextWeek/rtNextWeek.jpg> | <img src=examples/rayTracingRestOfYourLife/rtRestOfYourLife.jpg>

## [Dynamic scene update](examples/dynamic_update/)
Example to dynamically update the acceleration structure.

![](examples/dynamic_update/dynamic_update.gif)

## [Motion blur](examples/motion_blur)

![](examples/motion_blur/motion_blur.png)

## [Denoiser](examples/denoiser/)
> :warning: This example supported after OptiX 7.3

Optix denoiser example using normal and albedo buffers

![](examples/denoiser/denoiser.png)

## [Spectrum](examples/spectrum/)
Spectrum rendering

![](examples/spectrum/spectrum.jpg)

## [Volume](examples/pgVolume/)
Volume rendering with NanoVDB

![](examples/pgVolume/pgVolume.png)

## [Curves](examples/curves)
Scene rendered with curved mesh

![](examples/curves/curves.jpg)

## [Opacity micromap](examples/opacityMicromap/)
> :warning: This feature is supported after OptiX 7.6

Example to build opacity micromap from texture with alpha value

![](examples/opacityMicromap/opacityMicromap.png)
