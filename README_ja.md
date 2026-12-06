Languages | [English](README.md) | 日本語

# PRayGround

PRayGroundは、OptiX 7を用いたC++/CUDAライブラリで、GPUによるインタラクティブなレイトレーシングを楽しむための、簡単でスケーラブルな環境を提供します。これには、OptiX 7 APIのラッパーライブラリ、シェイプやマテリアル等のインスタンスごとにデバイス側のポインタを簡単に管理できる仕組み、直感的なセットアップとループ関数、CMakeによるビルドシステムが含まれており、App.h/cpp、main.cppを修正して、レイトレーシングコードを追加するだけで、GPUレイトレーシングを起動できます。

このプロジェクトには、読みやすさ、パフォーマンス、スケーラビリティを向上させるためにまだまだやることがたくさん残っています。何かアドバイスを頂ければ幸いです。

![output.png](examples/thumbnail/thumbnail.jpg)
1920 x 1080, 100000spp, 592.9s on NVIDIA RTX 3090

# :computer: Requirements
プロジェクトをビルドする前に、以下の要件、特にC++のコンパイラが `<concepts>` ヘッダー等のC++20の機能をサポートしているかどうか確認してください。

- CUDA Toolkit (Tested : 12.5)
- C++ compiler which supports C++20 
    - Linux (Tested : g++ 13.4.0)
    - Windows (Tested : Visual Studio 2022, version 17.14.19) 
- OptiX 8 (Tested : 8.0)
- CMake 3.21 minimum (Tested : cmake 3.31.9)

# :inbox_tray: Cloning
```
git clone https://github.com/uec-media-design-lab/PRayGround.git
cd PRayGround
git submodule update --init --recursive 
```

# :hammer: How to build
## Linux
コンパイルする前に，環境変数 `CC` と `CXX` をエクスポートしてください。これらの環境変数は、ターミナルを起動したときに自動的にエクスポートされるように、`~/.bashrc` ファイルへの記述を推奨します。
```
export CC=gcc-13
export CXX=g++-13
```
次に、以下のコマンドでビルドします。ターミナルで`ccmake`を実行するときもしくはccmakeのプロンプトで必ず`OptiX_INCLUDE`を設定してください。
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

コンパイルが完了すると、`build/bin`ディレクトリに実行ファイルが生成されます。
```
cd bin
./<app-name>
```

## Windows
Windowsでは、C++20の機能をサポートしている**Visual Studio 2022**の最新版が必要です。

CMakeの実行では、[cmake-gui](https://cmake.org/download/)を使用してください。

ビルドの手順は以下のとおりです。

1. cmake-gui を起動します。

2. ソースコードの場所（**Where is the source code**）には、`<path/to/PRayGround>` を設定してください。

3. バイナリの場所（**Where to build the binaries**）には、`<path/to/PRayGround>/build` を設定してください。

4. ウィンドウの下部にある `Configure` ボタンを押してください。ポップアップウィンドウが表示されたら、注意してビルドするプラットフォームの設定を選択してください。最近のC++の機能を使うためには、ジェネレーターとして **Visual Studio 17 2022** を選択し、OptiXは64-bitのビルドしかサポートしていないため、ジェネレーターのプラットフォームには **x64** を指定してください。

5. `Finish` ボタンを押すとビルド情報の収集が始まります。この際、`OptiX_PATH`のフィールドにOptiXのインストール先を指定してください。Windowsの場合、OptiXは`C:ProgramData\NVIDIA Corporation\OptiX SDK <your version>` に配置されています。

6. 処理が完了したら, `Generate` ボタンを押してください。

7. `build/` ディレクトリにある `PRayGround.sln` というソリューションファイルを開いてください。

8. IDEで `ソリューションのビルド` を実行します。コンパイルが成功すると、実行ファイルが `build/bin/Debug or Release` に作成されます。また、`<app-name>` プロジェクトをスタートアッププロジェクトとして設定し、`ローカル Windows デバッガー` を実行することで、レイトレーサーを簡単に実行できます。

## Mac
サポートしていません。

# :bulb: Create new application
openFrameworks のように、アプリごとに独立した CMake プロジェクトになっています。フレームワークは `PRayGround/build` で一度だけビルドし、各アプリはそれを参照して単体で configure / ビルドします。アプリを追加するときに `PRayGround/CMakeLists.txt` を編集する必要はありません。

1. フレームワークを一度ビルドします（[How to build](#hammer-how-to-build) を参照）。このとき `build/PRayGroundConfig.cmake` も生成されます。アプリで使う構成（Debug と Release など）はすべてビルドしておいてください。サンプルが不要なら `-DPRAYGROUND_BUILD_EXAMPLES=OFF` を指定して configure できます。

2. `apps/empty_app` を元に新しいアプリを生成します。アプリは PRayGround のツリーの外に置くこともできます。
```
# どの環境でも
cmake -DAPP=apps/myApp -P CMake/GenerateApp.cmake
# Windows (PowerShell)
.\appGenerator.ps1 apps\myApp
# Linux / Git Bash
./appGenerator.sh apps/myApp
```

3. アプリ専用のビルドディレクトリで configure / ビルドします。
```
cmake -S apps/myApp -B apps/myApp/build      # Windows では apps/myApp/build/myApp.sln が生成されます
cmake --build apps/myApp/build --config Release
```
実行ファイルは `apps/myApp/build/bin/(<Config>/)` に出力され、フレームワークの DLL もその隣にコピーされます。

### 補助スクリプト
`appBuild` を使うと、上の手順を1回で実行できます。フレームワークの差分ビルド（未 configure なら configure も）、アプリの configure（必要な場合だけ）、ビルド、必要なら実行まで行います。`appGenerator` からアプリ作成の直後に呼ぶこともできます。
```
# Windows (PowerShell)
.\appGenerator.ps1 apps\myApp -Build -Run        # 作成・ビルド・実行
.\appBuild.ps1 apps\myApp                        # ビルド（Release）
.\appBuild.ps1 apps\myApp -Config Debug -Run     # Debug でビルドして実行
.\appBuild.ps1 examples\pathtracing -Run         # サンプルにも使えます
.\appBuild.ps1 apps\myApp -Open                  # Visual Studio のソリューションを開く

# Linux / Git Bash
./appGenerator.sh apps/myApp --build --run
./appBuild.sh apps/myApp --config Debug --run
./appBuild.sh apps/myApp --open                 # Git Bash: Visual Studio のソリューションを開く
```
フレームワークがまだ configure されていない場合は、OptiX SDK のパスを指定するか（`-OptiXPath` / `--optix`）、環境変数 `OptiX_PATH` を設定してください。そのほかのオプション: `-Clean`/`--clean`（アプリを configure し直す）、`-SkipFramework`/`--skip-framework`、`-FrameworkBuildDir`/`--framework-build`（環境変数 `PRAYGROUND_BUILD_DIR` でも指定可）。


アプリの `CMakeLists.txt` は次のようになります。`.cu` ファイルは自動的に OptiX-IR/PTX にコンパイルされます。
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
別の場所にあるフレームワークのビルドを使うときは `-DPRayGround_DIR=<path/to/PRayGround/build>` を指定します。`examples/` 内のサンプルも同じ構成なので、`cmake -S examples/pathtracing -B examples/pathtracing/build` のように個別にビルドできます。従来どおり `PRayGround/CMakeLists.txt` に `add_subdirectory(apps/myApp)` を書いて、フレームワークのソリューションに含めることもできます。

# :art: Examples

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

# External libraries
- [glad](https://github.com/Dav1dde/glad) ... For OpenGL 
- [GLFW](https://github.com/glfw/glfw) ... For OpenGL
- [hapPLY](https://github.com/nmwsharp/happly) ... For loading PLY mesh
- [Dear ImGui](https://github.com/ocornut/imgui) ... For easy GUI usage
- [stb](https://github.com/nothings/stb) ... To read/write image of PNG, JPG format
- [tinyexr](https://github.com/syoyo/tinyexr/) ... To read/write(future work) image of OpenEXR format
- [tinyobjloader](https://github.com/tinyobjloader/tinyobjloader) ... For loading OBJ mesh
