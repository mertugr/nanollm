cmake_minimum_required(VERSION 3.16)
project(nanollm VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(NANOLLM_BUILD_TESTS "Build nanollm unit tests" ON)
option(NANOLLM_BUILD_CLI "Build nanollm CLI binary" ON)
option(NANOLLM_INSTALL "Generate install/export rules" ON)

add_library(nanollm
    src/tensor.cpp
    src/ops.cpp
    src/kv_cache.cpp
    src/weights.cpp
    src/quant.cpp
    src/model.cpp
    src/model_io.cpp
    src/tokenizer.cpp
    src/sampler.cpp
    src/generate.cpp
    src/meta.cpp
    src/chat.cpp
)
add_library(nanollm::nanollm ALIAS nanollm)

target_include_directories(nanollm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(nanollm PRIVATE /W4 /permissive-)
else()
    target_compile_options(nanollm PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=native" NANOLLM_HAS_MARCH_NATIVE)
if(NANOLLM_HAS_MARCH_NATIVE)
    target_compile_options(nanollm PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
else()
    target_compile_options(nanollm PRIVATE $<$<CONFIG:Release>:-O3>)
endif()

if(NANOLLM_BUILD_CLI)
    add_executable(nanollm_cli src/main.cpp)
    target_link_libraries(nanollm_cli PRIVATE nanollm)
    set_target_properties(nanollm_cli PROPERTIES OUTPUT_NAME nanollm)
    if(NOT MSVC)
        target_compile_options(nanollm_cli PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

if(NANOLLM_BUILD_TESTS)
    enable_testing()
    add_executable(nanollm_tests
        tests/test_main.cpp
        tests/test_tensor.cpp
        tests/test_ops.cpp
        tests/test_kv_cache.cpp
        tests/test_model.cpp
        tests/test_tokenizer.cpp
        tests/test_model_io.cpp
        tests/test_sampler_generate.cpp
        tests/test_meta_chat.cpp
        tests/test_runtime_contracts.cpp
        tests/test_quant.cpp
        tests/test_arch_gemma_mixtral.cpp
        tests/test_p0_correctness.cpp
    )
    target_link_libraries(nanollm_tests PRIVATE nanollm)
    target_include_directories(nanollm_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    if(NOT MSVC)
        target_compile_options(nanollm_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME nanollm_tests COMMAND nanollm_tests)
endif()

if(NANOLLM_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS nanollm
        EXPORT nanollmTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(DIRECTORY include/nanollm
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    if(NANOLLM_BUILD_CLI)
        install(TARGETS nanollm_cli
            EXPORT nanollmTargets
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()

    install(EXPORT nanollmTargets
        FILE nanollmTargets.cmake
        NAMESPACE nanollm::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nanollm
    )

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/nanollmConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/nanollmConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nanollm
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/nanollmConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/nanollmConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/nanollmConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nanollm
    )
endif()
