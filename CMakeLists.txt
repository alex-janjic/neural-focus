cmake_minimum_required(VERSION 3.22)

project(NeuralFocus VERSION 1.0.0 LANGUAGES C CXX OBJC OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "" FORCE)
set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum macOS version")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(NF_BUILD_TESTS "Build unit/integration tests and tools" ON)
option(NF_BUILD_PLUGIN "Build the Audio Unit" ON)
set(NF_SANITIZER "" CACHE STRING "Sanitizer for tests: address;undefined | thread | empty")

set(NF_THIRD_PARTY "${CMAKE_SOURCE_DIR}/third_party")
set(NF_MODEL_FILE "${CMAKE_SOURCE_DIR}/models/dpdfnet2_48khz_hr.nfm")
if(NOT EXISTS "${NF_MODEL_FILE}")
    message(FATAL_ERROR "Model ${NF_MODEL_FILE} missing. Run ./scripts/bootstrap.sh first.")
endif()
file(SHA256 "${NF_MODEL_FILE}" NF_MODEL_SHA256)
file(READ "${CMAKE_SOURCE_DIR}/models/manifest.json" NF_MANIFEST)
string(JSON NF_MODEL_SHA256_PINNED GET "${NF_MANIFEST}" production_model converted_sha256)
if(NOT NF_MODEL_SHA256 STREQUAL NF_MODEL_SHA256_PINNED)
    message(FATAL_ERROR "Model checksum ${NF_MODEL_SHA256} does not match manifest ${NF_MODEL_SHA256_PINNED}.")
endif()

if(NF_SANITIZER)
    string(REPLACE ";" "," _san "${NF_SANITIZER}")
    add_compile_options(-fsanitize=${_san} -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=${_san})
endif()

# --------------------------------------------------------------------------- core DSP / inference
add_library(nf_core STATIC
    src/inference/NeuralGraph.cpp
    src/inference/Gemm.cpp
    src/inference/DpdfnetEnhancer.cpp
    src/inference/ModelLoader.cpp
    src/audio/Resampler.cpp
    src/audio/AudioEngine.cpp)
target_include_directories(nf_core PUBLIC src)
target_compile_options(nf_core PRIVATE -Wall -Wextra -Wno-unused-parameter -O3 -ffp-contract=fast)
target_compile_definitions(nf_core PUBLIC NF_MODEL_SHA256="${NF_MODEL_SHA256}" ACCELERATE_NEW_LAPACK=1)
target_link_libraries(nf_core PUBLIC "-framework Accelerate")

# --------------------------------------------------------------------------- Audio Unit
if(NF_BUILD_PLUGIN AND NOT NF_SANITIZER)
    add_subdirectory(${NF_THIRD_PARTY}/JUCE ${CMAKE_BINARY_DIR}/JUCE EXCLUDE_FROM_ALL)

    juce_add_plugin(NeuralFocus
        PRODUCT_NAME "Neural Focus"
        COMPANY_NAME "Neural Focus"
        COMPANY_WEBSITE "https://github.com/neuralfocus"
        BUNDLE_ID "com.neuralfocus.audio"
        VERSION 1.0.0
        PLUGIN_MANUFACTURER_CODE Nfcs
        PLUGIN_CODE Nfoc
        DESCRIPTION "AI speech enhancement"
        FORMATS AU
        AU_MAIN_TYPE kAudioUnitType_Effect
        AU_SANDBOX_SAFE TRUE
        IS_SYNTH FALSE
        NEEDS_MIDI_INPUT FALSE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS FALSE
        COPY_PLUGIN_AFTER_BUILD FALSE
        HARDENED_RUNTIME_ENABLED TRUE)

    target_sources(NeuralFocus PRIVATE
        src/plugin/PluginProcessor.cpp
        src/plugin/PluginEditor.cpp
        src/ui/LookAndFeel.cpp
        src/ui/FocusKnob.cpp
        src/ui/LevelMeter.cpp)
    target_compile_definitions(NeuralFocus PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_REPORT_APP_USAGE=0
        DONT_SET_USING_JUCE_NAMESPACE=1
        NF_VERSION_STRING="${PROJECT_VERSION}")
    target_link_libraries(NeuralFocus
        PRIVATE nf_core juce::juce_audio_utils juce::juce_dsp
        PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags juce::juce_recommended_warning_flags)

    # Bundle the model and notices inside Neural Focus.component/Contents/Resources
    get_target_property(_au_dir NeuralFocus_AU JUCE_PLUGIN_ARTEFACT_FILE)
    add_custom_command(TARGET NeuralFocus_AU POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_au_dir}/Contents/Resources/licenses"
        COMMAND ${CMAKE_COMMAND} -E copy "${NF_MODEL_FILE}" "${_au_dir}/Contents/Resources/dpdfnet2_48khz_hr.nfm"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md" "${_au_dir}/Contents/Resources/THIRD_PARTY_NOTICES.md"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/models/licenses/DPDFNet-LICENSE.txt" "${_au_dir}/Contents/Resources/licenses/DPDFNet-LICENSE.txt"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/LICENSE" "${_au_dir}/Contents/Resources/licenses/NeuralFocus-LICENSE.txt"
        COMMAND codesign --force --sign - --options runtime --timestamp=none "${_au_dir}"
        COMMENT "Bundling model + notices and ad-hoc signing Neural Focus.component")
endif()

# --------------------------------------------------------------------------- tests and tools
if(NF_BUILD_TESTS)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    add_subdirectory(${NF_THIRD_PARTY}/googletest ${CMAKE_BINARY_DIR}/googletest EXCLUDE_FROM_ALL)

    add_library(nf_alloccounter SHARED tests/support/AllocCounter.cpp)
    target_include_directories(nf_alloccounter PUBLIC tests/support)
    add_library(nf_testsupport STATIC tests/support/WavFile.cpp)
    target_include_directories(nf_testsupport PUBLIC tests/support src)

    add_executable(nf_render tools/nf_render.cpp)
    target_link_libraries(nf_render PRIVATE nf_core nf_testsupport)

    add_executable(nf_bench tests/performance/nf_bench.cpp)
    target_link_libraries(nf_bench PRIVATE nf_core nf_testsupport nf_alloccounter)

    add_executable(nf_tests
        tests/unit/test_ring_buffer.cpp
        tests/unit/test_resampler.cpp
        tests/unit/test_neural_graph.cpp
        tests/unit/test_enhancer.cpp
        tests/unit/test_engine.cpp
        tests/integration/test_streaming.cpp
        tests/integration/test_reference.cpp)
    target_link_libraries(nf_tests PRIVATE nf_core nf_testsupport nf_alloccounter GTest::gtest_main)
    target_compile_definitions(nf_tests PRIVATE
        NF_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        NF_MODEL_PATH="${NF_MODEL_FILE}")

    # Native-vs-ONNX-Runtime validation (test-only dependency; the plugin never links ORT)
    set(_ort "${NF_THIRD_PARTY}/onnxruntime")
    if(EXISTS "${_ort}/include/onnxruntime_cxx_api.h" AND NOT NF_SANITIZER)
        target_sources(nf_tests PRIVATE tests/integration/test_onnx_parity.cpp)
        target_include_directories(nf_tests PRIVATE "${_ort}/include")
        target_link_libraries(nf_tests PRIVATE "${_ort}/lib/libonnxruntime.dylib")
        set_target_properties(nf_tests PROPERTIES BUILD_RPATH "${_ort}/lib")
        target_compile_definitions(nf_tests PRIVATE NF_HAVE_ORT=1
            NF_ONNX_PATH="${CMAKE_SOURCE_DIR}/models/cache/dpdfnet2_48khz_hr.onnx")
    endif()

    include(GoogleTest)
    enable_testing()
    gtest_discover_tests(nf_tests DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 1800)

    if(NF_BUILD_PLUGIN AND NOT NF_SANITIZER)
        add_executable(nf_auhost tests/integration/au_host.mm)
        target_link_libraries(nf_auhost PRIVATE nf_testsupport
            "-framework AudioToolbox" "-framework CoreAudio" "-framework AVFoundation"
            "-framework AppKit" "-framework CoreAudioKit" "-framework Foundation")
        target_compile_options(nf_auhost PRIVATE -fobjc-arc)
    endif()
endif()
