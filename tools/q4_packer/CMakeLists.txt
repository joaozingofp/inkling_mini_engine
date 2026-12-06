add_library(q4_packer_core STATIC
    checksum.cpp
    nocow_io.cpp
    safetensors_reader.cpp
    quant_packer.cpp
    engram_packer.cpp
)
target_include_directories(q4_packer_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(q4_packer_core PUBLIC
    qwen4_abi
    Threads::Threads
)

add_executable(q4_packer
    q4_packer_main.cpp
)
target_link_libraries(q4_packer PRIVATE q4_packer_core)

add_executable(q4_inspect
    q4_inspector.cpp
)
target_link_libraries(q4_inspect PRIVATE q4_packer_core)

if(BUILD_TESTING)
    file(GLOB _packer_test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
    foreach(_test_src IN LISTS _packer_test_sources)
        get_filename_component(_test_name "${_test_src}" NAME_WE)
        add_executable("${_test_name}" "${_test_src}")
        target_link_libraries("${_test_name}" PRIVATE q4_packer_core)
        target_compile_definitions("${_test_name}" PRIVATE
            QWEN4_PACKER_BIN="$<TARGET_FILE:q4_packer>"
            QWEN4_INSPECT_BIN="$<TARGET_FILE:q4_inspect>"
            QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        )
        add_test(NAME "q4_packer_${_test_name}" COMMAND "${_test_name}")
        set_tests_properties("q4_packer_${_test_name}" PROPERTIES LABELS "1A")
    endforeach()
endif()
