#!/bin/sh
# Create a new standalone PRayGround app from apps/empty_app.
#
#   ./appGenerator.sh apps/myApp
#   ./appGenerator.sh apps/myApp --build            # create, then build with appBuild.sh
#   ./appGenerator.sh apps/myApp --build --run      # ...and run it
#   ./appGenerator.sh apps/myApp --open             # ...or open it in Visual Studio
#
# Other options (-c/--config, --optix, ...) are passed to appBuild.sh.
# Works on Windows too without this wrapper:
#   cmake -DAPP=apps/myApp -P CMake/GenerateApp.cmake
set -e

if [ $# -lt 1 ]; then
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
APP=$1; shift

BUILD=0
for a in "$@"; do
    case "$a" in --build|-b|--run|-r|--open|-o) BUILD=1 ;; esac
done

cmake -DAPP="$APP" -P "$SCRIPT_DIR/CMake/GenerateApp.cmake"

if [ $BUILD -eq 1 ]; then
    # Drop --build/-b, forward the rest to appBuild.sh
    ARGS=""
    for a in "$@"; do
        case "$a" in --build|-b) ;; *) ARGS="$ARGS \"$a\"" ;; esac
    done
    eval "\"$SCRIPT_DIR/appBuild.sh\" \"$APP\" $ARGS"
fi
