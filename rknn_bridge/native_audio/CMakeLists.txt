cmake_minimum_required(VERSION 3.16)
project(rknn_audio_probe VERSION 0.7.0 LANGUAGES CXX)

add_executable(rknn-audio-probe audio_probe.cpp)
target_compile_features(rknn-audio-probe PRIVATE cxx_std_17)
set_target_properties(rknn-audio-probe PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    set_property(TARGET rknn-audio-probe PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if(MINGW)
    target_link_options(rknn-audio-probe PRIVATE -municode -static)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME wav-diagnostics COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/probe_contract.py" "$<TARGET_FILE:rknn-audio-probe>")
endif()
