#!/bin/sh
# Create a new standalone PRayGround app from apps/empty_app.
# Thin wrapper around CMake/GenerateApp.cmake (which also works on Windows:
#   cmake -DAPP=apps/myApp -P CMake/GenerateApp.cmake).

if [ $# -ne 1 ]; then
    echo "Usage: $0 <path/to/appName>"
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cmake -DAPP="$1" -P "$SCRIPT_DIR/CMake/GenerateApp.cmake"
