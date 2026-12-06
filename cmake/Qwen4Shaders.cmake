# ============================================================================
# Qwen4-35B-A3B SPIR-V Shader Build & Validation (Ready for 1B+, Non-Blocking 1A)
# Anchored to IMPLEMENTATION_PLAN_QWEN4.md §0.4
# ============================================================================

find_program(QWEN4_GLSLANG_VALIDATOR NAMES glslangValidator glslang)
find_program(QWEN4_SPIRV_VAL NAMES spirv-val)

set(QWEN4_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${QWEN4_SHADER_OUTPUT_DIR}")

if(QWEN4_GLSLANG_VALIDATOR AND QWEN4_SPIRV_VAL)
    set(QWEN4_SHADERS_TOOLING_READY TRUE)
    message(STATUS "Qwen4 Shaders: glslangValidator=${QWEN4_GLSLANG_VALIDATOR}, spirv-val=${QWEN4_SPIRV_VAL}")
else()
    set(QWEN4_SHADERS_TOOLING_READY FALSE)
    message(STATUS "Qwen4 Shaders: SPIR-V toolchain incomplete (non-blocking for Milestone 1A)")
endif()

# Compiles a GLSL compute shader to Vulkan 1.3 SPIR-V and validates with spirv-val.
# Outputs to ${QWEN4_SHADER_OUTPUT_DIR}/<name>.spv.
function(qwen4_add_shader TARGET_NAME COMP_SOURCE)
    if(NOT QWEN4_SHADERS_TOOLING_READY)
        message(FATAL_ERROR "Cannot build shader ${COMP_SOURCE}: glslangValidator and spirv-val are required.")
    endif()

    get_filename_component(_shader_name "${COMP_SOURCE}" NAME_WE)
    set(_out_spv "${QWEN4_SHADER_OUTPUT_DIR}/${_shader_name}.spv")
    file(GLOB _common_glslh CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/common/*.glslh")

    add_custom_command(
        OUTPUT "${_out_spv}"
        COMMAND "${QWEN4_GLSLANG_VALIDATOR}"
                -V
                --target-env vulkan1.3
                "-I${CMAKE_SOURCE_DIR}/shaders/common"
                "${COMP_SOURCE}"
                -o "${_out_spv}"
        COMMAND "${QWEN4_SPIRV_VAL}"
                --target-env vulkan1.3
                "${_out_spv}"
        DEPENDS "${COMP_SOURCE}" ${_common_glslh}
        COMMENT "Compiling & validating SPIR-V (vulkan1.3): ${_shader_name}.spv"
        VERBATIM
    )

    add_custom_target("${TARGET_NAME}" DEPENDS "${_out_spv}")
endfunction()
