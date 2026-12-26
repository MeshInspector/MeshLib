#!/bin/bash

# This is to be used when generating C/C# bindings through Emscripten on Linux. Not needed on Windows and Mac.

set -e

SCRIPT_DIR="$(dirname "$BASH_SOURCE")"

"$SCRIPT_DIR"/checkout_submodules.sh "$SCRIPT_DIR"/.. \
    thirdparty/imgui \
    thirdparty/mrbind \

"$SCRIPT_DIR"/checkout_submodules.sh "$SCRIPT_DIR"/../thirdparty/mrbind deps/cppdecl

"$SCRIPT_DIR"/fetch_cpm_thirdparty.sh eigen expected jsoncpp onetbb openvdb parallel-hashmap spdlog
