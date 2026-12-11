cmake_minimum_required(VERSION 3.25.2)
project(fheon_chapter3 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(CHAPTER3_ROUTE_PROBE_ONLY "Build and test routes without FHEON or OpenFHE" OFF)
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
enable_testing()

set(CHAPTER3_ROUTE_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/network_routes.generated.h")
# Regenerate before every build. The generator leaves identical output untouched.
add_custom_target(chapter3_route_table ALL
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/generate_network_routes.py"
            --config "${CMAKE_CURRENT_SOURCE_DIR}/network_config.json" --output "${CHAPTER3_ROUTE_HEADER}"
    BYPRODUCTS "${CHAPTER3_ROUTE_HEADER}"
    VERBATIM)
add_executable(route_probe route_probe.cpp)
add_dependencies(route_probe chapter3_route_table)
target_include_directories(route_probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

set(CHAPTER3_LEGACY_LENET
    "${CMAKE_CURRENT_SOURCE_DIR}/thesis-collection-20261210/timed-backend/lenet5_auto"
    CACHE FILEPATH "Existing LeNet5 binary used only for --check-plan")
add_test(NAME schedule_unit
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_schedule.py" -v)
if(NOT CHAPTER3_ROUTE_PROBE_ONLY)
    set(CHAPTER3_LENET_TEST_ARGS --worker "$<TARGET_FILE:lenet5_auto>")
endif()
add_test(NAME route_contract
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test_route_contract.py"
            --probe "$<TARGET_FILE:route_probe>" --generated "${CHAPTER3_ROUTE_HEADER}"
            --legacy-lenet "${CHAPTER3_LEGACY_LENET}" ${CHAPTER3_LENET_TEST_ARGS} -v)

if(CHAPTER3_ROUTE_PROBE_ONLY)
    return()
endif()
set(FHEON_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FHEON_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/..")
add_subdirectory("${FHEON_SOURCE}" "${CMAKE_BINARY_DIR}/upstream" EXCLUDE_FROM_ALL)
get_directory_property(FHEON_FLAGS DIRECTORY "${FHEON_SOURCE}" DEFINITION CMAKE_CXX_FLAGS)
set(CMAKE_CXX_FLAGS "${FHEON_FLAGS}")
function(chapter3_target name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE fheon)
    target_include_directories(${name} PRIVATE "${FHEON_SOURCE}/examples")
endfunction()
chapter3_target(resnet20_auto resnet_experiment.cpp)
chapter3_target(vgg11_auto vgg_experiment.cpp)
chapter3_target(lenet5_auto lenet5_auto.cpp)
add_dependencies(lenet5_auto chapter3_route_table)
target_include_directories(lenet5_auto PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/check_ckks.cpp")
    chapter3_target(check_ckks check_ckks.cpp)
    add_test(NAME ciphertext_operators COMMAND check_ckks)
endif()

