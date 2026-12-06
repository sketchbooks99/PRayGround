#!/bin/sh
# Build (and optionally run) a standalone PRayGround app.
#
#   ./appBuild.sh apps/myApp
#   ./appBuild.sh apps/myApp --config Debug --run
#   ./appBuild.sh examples/pathtracing --run
#
# Options:
#   -c, --config <cfg>     Release (default) | Debug | RelWithDebInfo | MinSizeRel
#   -r, --run              run the app after building
#   -o, --open             open the Visual Studio solution (Windows / Git Bash);
#                          builds and runs only if --run is also given
#       --clean            delete <app>/build before configuring
#       --skip-framework   don't build the framework target
#       --framework-build <dir>  framework build dir (default: <PRayGround>/build,
#                                or $PRAYGROUND_BUILD_DIR)
#       --optix <dir>      OptiX SDK dir, used if the framework isn't configured yet
#                          (default: $OptiX_PATH)
set -e

usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 1; }

ROOT=$(cd "$(dirname "$0")" && pwd)
APP=""
CONFIG=Release
RUN=0
OPEN=0
CLEAN=0
SKIP_FRAMEWORK=0
FRAMEWORK_BUILD=${PRAYGROUND_BUILD_DIR:-$ROOT/build}
OPTIX=${OptiX_PATH:-}

while [ $# -gt 0 ]; do
    case "$1" in
        -c|--config) CONFIG=$2; shift 2 ;;
        -r|--run) RUN=1; shift ;;
        -o|--open) OPEN=1; shift ;;
        --clean) CLEAN=1; shift ;;
        --skip-framework) SKIP_FRAMEWORK=1; shift ;;
        --framework-build) FRAMEWORK_BUILD=$2; shift 2 ;;
        --optix) OPTIX=$2; shift 2 ;;
        -h|--help) usage ;;
        -*) echo "Unknown option: $1"; usage ;;
        *) APP=$1; shift ;;
    esac
done

[ -n "$APP" ] || usage
[ -d "$APP" ] || { echo "App directory '$APP' not found."; exit 1; }
APP_DIR=$(cd "$APP" && pwd)
[ -f "$APP_DIR/CMakeLists.txt" ] || { echo "'$APP_DIR' has no CMakeLists.txt."; exit 1; }
APP_NAME=$(basename "$APP_DIR")
APP_BUILD=$APP_DIR/build
mkdir -p "$FRAMEWORK_BUILD" 2>/dev/null || true
FRAMEWORK_BUILD=$(cd "$FRAMEWORK_BUILD" && pwd)

step() { printf '\033[36m==> %s\033[0m\n' "$1"; }

# --- 1. Framework -----------------------------------------------------------
if [ $SKIP_FRAMEWORK -eq 0 ]; then
    if [ ! -f "$FRAMEWORK_BUILD/PRayGroundConfig.cmake" ]; then
        if [ -z "$OPTIX" ]; then
            echo "Framework is not configured in '$FRAMEWORK_BUILD'. Pass --optix <OptiX SDK dir> or set OptiX_PATH."
            exit 1
        fi
        step "Configuring framework in $FRAMEWORK_BUILD"
        cmake -S "$ROOT" -B "$FRAMEWORK_BUILD" -DOptiX_PATH="$OPTIX" -DCMAKE_BUILD_TYPE="$CONFIG"
    fi
    step "Building framework ($CONFIG)"
    cmake --build "$FRAMEWORK_BUILD" --config "$CONFIG" --target prayground --parallel
elif [ ! -f "$FRAMEWORK_BUILD/PRayGroundConfig.cmake" ]; then
    echo "'$FRAMEWORK_BUILD/PRayGroundConfig.cmake' not found. Build the framework first."
    exit 1
fi

# --- 2. Configure app ---------------------------------------------------------
if [ $CLEAN -eq 1 ] && [ -d "$APP_BUILD" ]; then
    step "Removing $APP_BUILD"
    rm -rf "$APP_BUILD"
fi
if [ ! -f "$APP_BUILD/CMakeCache.txt" ]; then
    step "Configuring $APP_NAME"
    cmake -S "$APP_DIR" -B "$APP_BUILD" -DPRayGround_DIR="$FRAMEWORK_BUILD" -DCMAKE_BUILD_TYPE="$CONFIG"
fi

if [ $OPEN -eq 1 ]; then
    SLN="$APP_BUILD/$APP_NAME.sln"
    [ -f "$SLN" ] || SLN=$(ls "$APP_BUILD"/*.sln 2>/dev/null | head -n 1)
    if [ -z "$SLN" ]; then
        echo "No .sln found in $APP_BUILD (--open needs a Visual Studio generator)."
        exit 1
    fi
    step "Opening $SLN"
    if command -v cygpath >/dev/null 2>&1; then
        # Git Bash / MSYS: let Windows open the .sln with its associated program
        MSYS2_ARG_CONV_EXCL="*" cmd.exe /c start "" "$(cygpath -w "$SLN")"
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$SLN"
    else
        echo "Don't know how to open $SLN on this system."
        exit 1
    fi
    [ $RUN -eq 1 ] || exit 0
fi

# --- 3. Build / run app -----------------------------------------------------
step "Building $APP_NAME ($CONFIG)"
cmake --build "$APP_BUILD" --config "$CONFIG" --parallel

EXE=""
for f in "$APP_BUILD/bin/$CONFIG/$APP_NAME" "$APP_BUILD/bin/$CONFIG/$APP_NAME.exe" \
         "$APP_BUILD/bin/$APP_NAME" "$APP_BUILD/bin/$APP_NAME.exe"; do
    if [ -f "$f" ]; then EXE=$f; break; fi
done
printf '\033[32m==> Built: %s\033[0m\n' "${EXE:-(not found under $APP_BUILD/bin)}"

if [ $RUN -eq 1 ]; then
    [ -n "$EXE" ] || { echo "Executable not found."; exit 1; }
    step "Running $APP_NAME"
    cd "$(dirname "$EXE")"
    exec "$EXE"
fi
