# Tier 1 (CLAP, VST3, AUv2) and Tier 1b (ARA2) plugin target configuration.
# All targets link against `stem_fission_core` (zero external dependencies) and keep the MIT license intact.
#
# Expected vendor SDKs on Windows / macOS dev machines (pass via -D...):
#   - CLAP:         https://github.com/free-audio/clap         (MIT)  -> -DSTEM_FISSION_CLAP_DIR=...
#   - clap-wrapper: https://github.com/free-audio/clap-wrapper (MIT)  -> -DSTEM_FISSION_CLAP_WRAPPER_DIR=...
#   - VST3 SDK:     https://github.com/steinbergmedia/vst3sdk  (MIT, >= v3.8.0) -> -DSTEM_FISSION_VST3_SDK_DIR=...
#   - ARA SDK:      https://github.com/Celemony/ARA_SDK        (Tier 1b) -> -DSTEM_FISSION_ARA_SDK_DIR=...

option(STEM_FISSION_ENABLE_CLAP "Enable Tier 1 CLAP plugin target" OFF)
option(STEM_FISSION_ENABLE_VST3 "Enable Tier 1 VST3 plugin target via clap-wrapper (VST3 SDK >= 3.8.0 MIT)" OFF)
option(STEM_FISSION_ENABLE_AUV2 "Enable Tier 1 AUv2 plugin target via clap-wrapper (macOS only)" OFF)
option(STEM_FISSION_ENABLE_ARA2 "Enable Tier 1b ARA2 clip-mode extension" OFF)

set(STEM_FISSION_CLAP_DIR "" CACHE PATH "Path to free-audio/clap checkout (MIT)")
set(STEM_FISSION_CLAP_WRAPPER_DIR "" CACHE PATH "Path to free-audio/clap-wrapper checkout (MIT)")
set(STEM_FISSION_VST3_SDK_DIR "" CACHE PATH "Path to Steinberg VST3 SDK >= v3.8.0 checkout (MIT)")
set(STEM_FISSION_ARA_SDK_DIR "" CACHE PATH "Path to Celemony ARA_SDK checkout")

function(stem_fission_configure_plugin_formats)
    if(STEM_FISSION_ENABLE_CLAP OR STEM_FISSION_ENABLE_VST3 OR STEM_FISSION_ENABLE_AUV2)
        if(NOT STEM_FISSION_CLAP_DIR)
            message(FATAL_ERROR
                "STEM_FISSION_ENABLE_CLAP/VST3/AUV2 requires -DSTEM_FISSION_CLAP_DIR=<path/to/clap>")
        endif()
    endif()

    if(STEM_FISSION_ENABLE_VST3)
        if(NOT STEM_FISSION_CLAP_WRAPPER_DIR OR NOT STEM_FISSION_VST3_SDK_DIR)
            message(FATAL_ERROR
                "STEM_FISSION_ENABLE_VST3 requires -DSTEM_FISSION_CLAP_WRAPPER_DIR and -DSTEM_FISSION_VST3_SDK_DIR (>= v3.8.0 MIT)")
        endif()
    endif()

    if(STEM_FISSION_ENABLE_AUV2)
        if(NOT APPLE)
            message(FATAL_ERROR "STEM_FISSION_ENABLE_AUV2 is only supported on macOS.")
        endif()
        if(NOT STEM_FISSION_CLAP_WRAPPER_DIR)
            message(FATAL_ERROR
                "STEM_FISSION_ENABLE_AUV2 requires -DSTEM_FISSION_CLAP_WRAPPER_DIR=<path/to/clap-wrapper>")
        endif()
    endif()

    if(STEM_FISSION_ENABLE_ARA2)
        if(NOT STEM_FISSION_ARA_SDK_DIR)
            message(FATAL_ERROR
                "STEM_FISSION_ENABLE_ARA2 requires -DSTEM_FISSION_ARA_SDK_DIR=<path/to/ARA_SDK>")
        endif()
    endif()

    if(STEM_FISSION_ENABLE_CLAP OR STEM_FISSION_ENABLE_VST3 OR STEM_FISSION_ENABLE_AUV2 OR STEM_FISSION_ENABLE_ARA2)
        message(STATUS "stem-fission plugin formats: CLAP=${STEM_FISSION_ENABLE_CLAP} VST3=${STEM_FISSION_ENABLE_VST3} AUV2=${STEM_FISSION_ENABLE_AUV2} ARA2=${STEM_FISSION_ENABLE_ARA2}")
        message(STATUS "NOTE: Wire plugin/clap_entry.cpp + platform IModelBackend (OrtBackend.cpp / CoreMLBackend.mm) on Windows/macOS host builds.")
    endif()
endfunction()
