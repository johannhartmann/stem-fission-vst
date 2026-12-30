cmake_minimum_required(VERSION 3.21)
project(stem_fission_vst VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(stem_fission_core STATIC
    src/sha256.cpp
    src/manifest.cpp
    src/dsp.cpp
    src/processor.cpp
    src/wav_io.cpp
)
target_include_directories(stem_fission_core PUBLIC include)
if(MSVC)
    target_compile_options(stem_fission_core PRIVATE /W4 /O2 /fp:precise)
else()
    target_compile_options(stem_fission_core PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

option(STEM_FISSION_BUILD_TESTS "Build core verification tests" ON)
option(STEM_FISSION_BUILD_STANDALONE "Build Tier 1b standalone WAV CLI" ON)

if(STEM_FISSION_BUILD_STANDALONE)
    add_executable(stem_fission_standalone apps/stem_fission_cli.cpp)
    target_link_libraries(stem_fission_standalone PRIVATE stem_fission_core)
    if(MSVC)
        target_compile_options(stem_fission_standalone PRIVATE /W4 /O2 /fp:precise)
    else()
        target_compile_options(stem_fission_standalone PRIVATE -Wall -Wextra -Wpedantic -O3)
    endif()
endif()

include(cmake/plugin_targets.cmake)
stem_fission_configure_plugin_formats()

if(STEM_FISSION_BUILD_TESTS)
    enable_testing()
    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE stem_fission_core)
    add_test(NAME stem_fission_core_tests COMMAND test_core)
    if(DEFINED STEM_FISSION_GOLD_DIR)
        add_test(
            NAME stem_fission_dsp_gold_parity
            COMMAND test_core "${STEM_FISSION_GOLD_DIR}"
        )
    endif()
endif()