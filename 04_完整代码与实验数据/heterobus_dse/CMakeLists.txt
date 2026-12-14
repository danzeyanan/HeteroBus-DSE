cmake_minimum_required(VERSION 3.20)
project(HeteroBusDSE VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HETEROBUS_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer (links PThreads SystemC)" OFF)

# Dual SystemC 3.0.1 prefix selection:
# - ASan/UBSan build -> third_party/install_asan (ENABLE_PTHREADS=ON for sanitizer compatibility)
# - Release build    -> third_party/install_release (ENABLE_PTHREADS=OFF, Accellera QuickThreads fibers)
if(HETEROBUS_ENABLE_ASAN)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_asan")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_asan")
    else()
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
    endif()
else()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_release")
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install_release")
    else()
        set(HETEROBUS_SYSTEMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.local/systemc")
    endif()
endif()

message(STATUS "HeteroBus-DSE SystemC prefix: ${HETEROBUS_SYSTEMC_DIR} (ASAN=${HETEROBUS_ENABLE_ASAN})")
list(PREPEND CMAKE_PREFIX_PATH "${HETEROBUS_SYSTEMC_DIR}")
find_package(SystemCLanguage CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(GTest REQUIRED)
find_package(Threads REQUIRED)

set(HETEROBUS_SYSTEMC_LIBDIR "${HETEROBUS_SYSTEMC_DIR}/lib")
if(EXISTS "${HETEROBUS_SYSTEMC_DIR}/lib64" AND NOT EXISTS "${HETEROBUS_SYSTEMC_DIR}/lib/libsystemc.so")
    set(HETEROBUS_SYSTEMC_LIBDIR "${HETEROBUS_SYSTEMC_DIR}/lib64")
endif()

set(HETEROBUS_SAN_FLAGS "")
if(HETEROBUS_ENABLE_ASAN)
    set(HETEROBUS_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()

add_library(heterobus_core STATIC
    cpp/src/axi4_helpers.cpp
    cpp/src/arbiters.cpp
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

target_compile_options(heterobus_core PRIVATE -Wall -Wextra -Wpedantic ${HETEROBUS_SAN_FLAGS})
target_link_options(heterobus_core PUBLIC ${HETEROBUS_SAN_FLAGS})

# Single-run CLI binary
add_executable(heterobus_sc_cli cpp/cli/main.cpp)
target_link_libraries(heterobus_sc_cli PRIVATE heterobus_core)
target_compile_options(heterobus_sc_cli PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
target_link_options(heterobus_sc_cli PRIVATE ${HETEROBUS_SAN_FLAGS})

# Fork-isolated persistent worker binary
add_executable(heterobus_sc_worker cpp/cli/worker_main.cpp)
target_link_libraries(heterobus_sc_worker PRIVATE heterobus_core)
target_compile_options(heterobus_sc_worker PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
target_link_options(heterobus_sc_worker PRIVATE ${HETEROBUS_SAN_FLAGS})

# Set RPATH so binaries find their matching libsystemc.so without LD_LIBRARY_PATH hacks
set_target_properties(heterobus_sc_cli heterobus_sc_worker PROPERTIES
    BUILD_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
    INSTALL_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
)

enable_testing()
add_executable(heterobus_tests cpp/tests/test_heterobus_core.cpp)
target_link_libraries(heterobus_tests PRIVATE heterobus_core GTest::gtest)
target_compile_options(heterobus_tests PRIVATE -Wall -Wextra ${HETEROBUS_SAN_FLAGS})
target_link_options(heterobus_tests PRIVATE ${HETEROBUS_SAN_FLAGS})
set_target_properties(heterobus_tests PROPERTIES
    BUILD_RPATH "${HETEROBUS_SYSTEMC_LIBDIR}"
)

include(GoogleTest)
gtest_discover_tests(heterobus_tests)
