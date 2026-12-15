cmake_minimum_required(VERSION 3.20)
project(HeteroBusDSE VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HETEROBUS_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer (links PThreads SystemC)" OFF)
option(HETEROBUS_FETCH_DEPS "Auto-fetch missing C++ dependencies (SystemC 3.0.1, nlohmann_json, GTest) via FetchContent" ON)

# Dual SystemC 3.0.1 prefix selection:
# - ASan/UBSan build -> third_party/install_asan (ENABLE_PTHREADS=ON for sanitizer compatibility)
# - Release build    -> third_party/install_release (ENABLE_PTHREADS=OFF, QuickThreads on Linux / WinFiber on Windows)
if(HETEROBUS_ENABLE_ASAN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_asan")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_asan")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
    endif()
else()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_release")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_release")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
    endif()
endif()

if(DEFINED HETEROBUS_SYSTEMC_DIR)
    message(STATUS "HeteroBus-DSE SystemC prefix: ${HETEROBUS_SYSTEMC_DIR} (ASAN=${HETEROBUS_ENABLE_ASAN})")
    list(PREPEND CMAKE_PREFIX_PATH "${HETEROBUS_SYSTEMC_DIR}")
endif()

find_package(SystemCLanguage CONFIG QUIET NO_CMAKE_PACKAGE_REGISTRY)
find_package(nlohmann_json CONFIG QUIET)
find_package(GTest CONFIG QUIET)
find_package(Threads REQUIRED)

if(HETEROBUS_FETCH_DEPS)
    include(FetchContent)

    if(NOT TARGET SystemC::systemc)
        message(STATUS "SystemCLanguage not found locally; fetching Accellera SystemC 3.0.1...")
        set(ENABLE_PTHREADS ${HETEROBUS_ENABLE_ASAN} CACHE BOOL "" FORCE)
        set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            systemc
            GIT_REPOSITORY https://github.com/accellera-official/systemc.git
            GIT_TAG 3.0.1
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(systemc)
        if(TARGET systemc AND NOT TARGET SystemC::systemc)
            add_library(SystemC::systemc ALIAS systemc)
        endif()
    endif()

    if(NOT TARGET nlohmann_json::nlohmann_json)
        message(STATUS "nlohmann_json not found locally; fetching v3.11.3...")
        set(JSON_BuildTests OFF CACHE INTERNAL "")
        FetchContent_Declare(
            nlohmann_json
            GIT_REPOSITORY https://github.com/nlohmann/json.git
            GIT_TAG v3.11.3
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()

    if(NOT TARGET GTest::gtest)
        message(STATUS "GTest not found locally; fetching googletest v1.14.0...")
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

if(NOT TARGET SystemC::systemc)
    message(FATAL_ERROR "SystemC::systemc target not found. Run scripts/bootstrap_toolchain.sh or enable HETEROBUS_FETCH_DEPS.")
endif()
if(NOT TARGET nlohmann_json::nlohmann_json)
    message(FATAL_ERROR "nlohmann_json::nlohmann_json target not found.")
endif()
if(NOT TARGET GTest::gtest)
    message(FATAL_ERROR "GTest::gtest target not found.")
endif()

set(HETEROBUS_SYSTEMC_LIBDIR "")
if(DEFINED HETEROBUS_SYSTEMC_DIR)
    set(HETEROBUS_SYSTEMC_LIBDIR "${HETEROBUS_SYSTEMC_DIR}/lib")
    if(EXISTS "${HETEROBUS_SYSTEMC_DIR}/lib64" AND NOT EXISTS "${HETEROBUS_SYSTEMC_DIR}/lib/libsystemc.so")
        set(HETEROBUS_SYSTEMC_LIBDIR "${HETEROBUS_SYSTEMC_DIR}/lib64")
    endif()
endif()

set(HETEROBUS_SAN_FLAGS "")
if(HETEROBUS_ENABLE_ASAN AND NOT MSVC)
    set(HETEROBUS_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()

add_library(heterobus_core STATIC
    cpp/src/axi4_helpers.cpp
    cpp/src/arbiters.cpp
    cpp/src/bridge.cpp
    cpp/src/memory_target.cpp
    cpp/src/topologies.cpp
    cpp/src/initiators.cpp
    cpp/src/perfetto_exporter.cpp
    cpp/src/sc_simulation_runner.cpp
)

target_include_directories(heterobus_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

target_link_libraries(heterobus_core PUBLIC
    SystemC::systemc
    nlohmann_json::nlohmann_json
    Threads::Threads
)

if(MSVC)
    target_compile_definitions(heterobus_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(heterobus_core PUBLIC /EHsc /bigobj /permissive- /utf-8 /vmg)
    target_compile_options(heterobus_core PRIVATE /W4)
else()
    target_compile_options(heterobus_core PRIVATE -Wall -Wextra -Wpedantic ${HETEROBUS_SAN_FLAGS})
    target_link_options(heterobus_core PUBLIC ${HETEROBUS_SAN_FLAGS})
endif()

# Single-run CLI binary
add_executable(heterobus_sc_cli cpp/cli/main.cpp)
target_link_libraries(heterobus_sc_cli PRIVATE heterobus_core)
if(MSVC)
    target_compile_options(heterobus_sc_cli PRIVATE /W4)
else()
    target_compile_options(heterobus_sc_cli PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
    target_link_options(heterobus_sc_cli PRIVATE ${HETEROBUS_SAN_FLAGS})
endif()

# Process-isolated persistent worker binary (POSIX fork / Win32 CreateProcess)
add_executable(heterobus_sc_worker cpp/cli/worker_main.cpp)
target_link_libraries(heterobus_sc_worker PRIVATE heterobus_core)
if(MSVC)
    target_compile_options(heterobus_sc_worker PRIVATE /W4)
else()
    target_compile_options(heterobus_sc_worker PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
    target_link_options(heterobus_sc_worker PRIVATE ${HETEROBUS_SAN_FLAGS})
endif()

# Set RPATH on POSIX so binaries find matching libsystemc.so without LD_LIBRARY_PATH hacks
if(NOT WIN32 AND NOT "${HETEROBUS_SYSTEMC_LIBDIR}" STREQUAL "")
    set_target_properties(heterobus_sc_cli heterobus_sc_worker PROPERTIES
        BUILD_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
        INSTALL_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
    )
endif()

enable_testing()
add_executable(heterobus_tests cpp/tests/test_heterobus_core.cpp)
target_link_libraries(heterobus_tests PRIVATE heterobus_core GTest::gtest)
if(MSVC)
    target_compile_options(heterobus_tests PRIVATE /W4)
else()
    target_compile_options(heterobus_tests PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
    target_link_options(heterobus_tests PRIVATE ${HETEROBUS_SAN_FLAGS})
    if(NOT "${HETEROBUS_SYSTEMC_LIBDIR}" STREQUAL "")
        set_target_properties(heterobus_tests PROPERTIES
            BUILD_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
        )
    endif()
endif()

include(GoogleTest)
gtest_discover_tests(heterobus_tests)
