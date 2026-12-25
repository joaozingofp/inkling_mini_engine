cmake_minimum_required(VERSION 3.24)
project(qwen4_mini_engine VERSION 1.2.0 LANGUAGES C CXX)

include(CTest)
include(cmake/Qwen4Options.cmake)
include(cmake/Qwen4Shaders.cmake)

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(Vulkan REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
pkg_check_modules(PCRE2_8 REQUIRED IMPORTED_TARGET libpcre2-8)

# ============================================================================
# Milestone 1A: Unified ABI Interface Library (include/qwen4/)
# ============================================================================
add_library(qwen4_abi INTERFACE)
target_include_directories(qwen4_abi INTERFACE
    "${CMAKE_SOURCE_DIR}/include"
)
target_link_libraries(qwen4_abi INTERFACE qwen4_compile_options)
target_compile_definitions(qwen4_abi INTERFACE
    QWEN4_SHADER_DIR="${QWEN4_SHADER_OUTPUT_DIR}"
)

# ============================================================================
# Milestone 1A: ABI & Hybrid Quantization Guard Tests (tests/1a/)
# ============================================================================
if(BUILD_TESTING)
    add_executable(test_1a_abi_hq_guards
        tests/1a/test_abi_and_hq_guards.cpp
    )
    target_link_libraries(test_1a_abi_hq_guards PRIVATE qwen4_abi)
    add_test(NAME test_1a_abi_hq_guards COMMAND test_1a_abi_hq_guards)
    set_tests_properties(test_1a_abi_hq_guards PROPERTIES LABELS "1A")
endif()

# ============================================================================
# Milestone 1A: C++20 Packer, Engram Packer & Inspector (tools/q4_packer/)
# ============================================================================
if(EXISTS "${CMAKE_SOURCE_DIR}/tools/q4_packer/CMakeLists.txt")
    add_subdirectory(tools/q4_packer)
elseif(EXISTS "${CMAKE_SOURCE_DIR}/tools/q4_packer/q4_packer_main.cpp")
    set(_q4_packer_lib_sources
        tools/q4_packer/checksum.cpp
        tools/q4_packer/quant_packer.cpp
        tools/q4_packer/engram_packer.cpp
    )
    set(_q4_packer_existing_lib_sources "")
    foreach(_src IN LISTS _q4_packer_lib_sources)
        if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
            list(APPEND _q4_packer_existing_lib_sources "${_src}")
        endif()
    endforeach()

    add_library(q4_packer_core STATIC ${_q4_packer_existing_lib_sources})
    target_include_directories(q4_packer_core PUBLIC "${CMAKE_SOURCE_DIR}/tools/q4_packer")
    target_link_libraries(q4_packer_core PUBLIC qwen4_abi Threads::Threads)

    add_executable(q4_packer tools/q4_packer/q4_packer_main.cpp)
    target_link_libraries(q4_packer PRIVATE q4_packer_core)

    if(EXISTS "${CMAKE_SOURCE_DIR}/tools/q4_packer/q4_inspector.cpp")
        add_executable(q4_inspect tools/q4_packer/q4_inspector.cpp)
        target_link_libraries(q4_inspect PRIVATE q4_packer_core)
    endif()

    if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tools/q4_packer/tests")
        file(GLOB _packer_test_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tools/q4_packer/tests/*.cpp")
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
endif()

# ============================================================================
# Milestone 1A: Python Reference Oracle & KLD Gate Tests (tools/oracle/tests/)
# ============================================================================
if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tools/oracle/tests")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pytest"
        RESULT_VARIABLE _qwen4_has_pytest
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(_qwen4_has_pytest EQUAL 0)
        add_test(
            NAME test_1a_oracle_suite
            COMMAND "${Python3_EXECUTABLE}" -m pytest -v "${CMAKE_SOURCE_DIR}/tools/oracle/tests"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        )
    else()
        add_test(
            NAME test_1a_oracle_suite
            COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s "${CMAKE_SOURCE_DIR}/tools/oracle/tests" -t "${CMAKE_SOURCE_DIR}" -v
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        )
    endif()
    set_tests_properties(test_1a_oracle_suite PROPERTIES LABELS "1A")
endif()

# ============================================================================
# Milestone 1B: SPIR-V Selftest Shaders (shaders/selftest/)
# ============================================================================
set(_qwen4_1b_shader_targets "")
set(_qwen4_1b_shader_files
    shaders/selftest/coopmat_lanemap_selftest.comp
    shaders/selftest/e2m1_numeric_selftest.comp
    shaders/selftest/rebar_wakeup_selftest.comp
)
foreach(_comp IN LISTS _qwen4_1b_shader_files)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_comp}")
        get_filename_component(_sname "${_comp}" NAME_WE)
        qwen4_add_shader("qwen4_spv_${_sname}" "${CMAKE_SOURCE_DIR}/${_comp}")
        list(APPEND _qwen4_1b_shader_targets "qwen4_spv_${_sname}")
    endif()
endforeach()

if(_qwen4_1b_shader_targets)
    add_custom_target(qwen4_shaders_1b ALL DEPENDS ${_qwen4_1b_shader_targets})
endif()

# ============================================================================
# Milestone 1C: SPIR-V Decode & Prefill Shaders (shaders/decode/, shaders/prefill/)
# ============================================================================
set(_qwen4_1c_shader_targets "")
set(_qwen4_1c_shader_files
    # Shared (8)
    shaders/decode/hc_pre_mix_rebar_merge.comp
    shaders/decode/hc_post_mixer_pre_moe.comp
    shaders/decode/hc_wup_combine_nvfp4.comp
    shaders/decode/dense_nvfp4_gemv.comp
    shaders/decode/router_fp16_gemv_q4.comp
    shaders/decode/router_top8_ert_dispatch_q4.comp
    shaders/decode/moe_nvfp4_gate_up_swiglu_q4.comp
    shaders/decode/moe_nvfp4_down_proj_q4.comp
    # Slice A: GDN + Entry-L1 PLE (6)
    shaders/decode/gdn_inproj_nvfp4.comp
    shaders/decode/gdn_conv1d_silu_l2norm.comp
    shaders/decode/gated_deltanet_decode.comp
    shaders/decode/gated_deltanet_rollback_commit.comp
    shaders/decode/engram_l1_poll_wait.comp
    shaders/decode/engram_l1_gate_conv_fuse.comp
    # Slice B: QSA + Prefill (7)
    shaders/decode/qsa_qkv_idx_nvfp4.comp
    shaders/decode/qsa_rope_kv_nvfp4_append.comp
    shaders/decode/qsa_indexer_score_hist.comp
    shaders/decode/qsa_indexer_top512_select.comp
    shaders/decode/qsa_sparse_attn_nvfp4.comp
    shaders/decode/qsa_splitk_lse_reduce.comp
    shaders/prefill/prefill_fa2_hd256.comp
    # Milestone 1G Slice 2 & 4: Planar Q8_0_BLK32 Dense, Fused HC W_up & Shared Expert Shaders (6)
    shaders/decode/dense_q8_gemv.comp
    shaders/decode/hc_wup_combine_q8.comp
    shaders/decode/gdn_inproj_q8.comp
    shaders/decode/qsa_qkv_idx_q8.comp
    shaders/decode/shared_expert_q8_gate_up_swiglu_q4.comp
    shaders/decode/shared_expert_q8_down_proj_q4.comp
)
foreach(_comp IN LISTS _qwen4_1c_shader_files)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_comp}")
        get_filename_component(_sname "${_comp}" NAME_WE)
        qwen4_add_shader("qwen4_spv_${_sname}" "${CMAKE_SOURCE_DIR}/${_comp}")
        list(APPEND _qwen4_1c_shader_targets "qwen4_spv_${_sname}")
    endif()
endforeach()

if(_qwen4_1c_shader_targets)
    add_custom_target(qwen4_shaders_1c ALL DEPENDS ${_qwen4_1c_shader_targets})
endif()

# ============================================================================
# Milestone 1D: SPIR-V 40-Layer Decode, LM Head, MTP & Rollback Shaders
# ============================================================================
set(_qwen4_1d_shader_targets "")
set(_qwen4_1d_shader_files
    shaders/decode/decode_indirect_setup_q4.comp
    shaders/decode/embed_hc_init_q4.comp
    shaders/decode/final_hc_collapse_q4.comp
    shaders/decode/lm_head_q8_gemv_q4.comp
    shaders/decode/lm_head_argmax_topk_q4.comp
    shaders/decode/mtp_fusion_norm_q4.comp
    shaders/decode/gdn_conv_rollback_commit.comp
)
foreach(_comp IN LISTS _qwen4_1d_shader_files)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_comp}")
        get_filename_component(_sname "${_comp}" NAME_WE)
        qwen4_add_shader("qwen4_spv_${_sname}" "${CMAKE_SOURCE_DIR}/${_comp}")
        list(APPEND _qwen4_1d_shader_targets "qwen4_spv_${_sname}")
    endif()
endforeach()

if(_qwen4_1d_shader_targets)
    add_custom_target(qwen4_shaders_1d ALL DEPENDS ${_qwen4_1d_shader_targets})
endif()

# ============================================================================
# Phase 2A Slice 1: SPIR-V Prefill Core Kernels (shaders/prefill/)
# ============================================================================
set(_qwen4_2a_shader_targets "")
set(_qwen4_2a_shader_files
    shaders/prefill/prefill_q8_wmma.comp
    shaders/prefill/prefill_nvfp4_wmma.comp
    shaders/prefill/prefill_q3_wmma.comp
    shaders/prefill/gdn_conv1d_prefill.comp
    shaders/prefill/gdn_prefill_wy32.comp
    shaders/prefill/hc_prefill_ops.comp
    shaders/prefill/ple_prefill_gate_conv.comp
    shaders/prefill/qsa_rope_kv_nvfp4_prefill.comp
    shaders/prefill/qsa_indexer_prefill_score_hist.comp
    shaders/prefill/qsa_indexer_prefill_top512.comp
    shaders/prefill/qsa_sparse_prefill_nvfp4.comp
    shaders/prefill/qsa_gate_apply_prefill.comp
    shaders/prefill/prefill_fp16_gemm.comp
    shaders/prefill/prefill_moe_aux.comp
)
foreach(_comp IN LISTS _qwen4_2a_shader_files)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_comp}")
        get_filename_component(_sname "${_comp}" NAME_WE)
        qwen4_add_shader("qwen4_spv_${_sname}" "${CMAKE_SOURCE_DIR}/${_comp}")
        list(APPEND _qwen4_2a_shader_targets "qwen4_spv_${_sname}")
    endif()
endforeach()

if(_qwen4_2a_shader_targets)
    add_custom_target(qwen4_shaders_2a ALL DEPENDS ${_qwen4_2a_shader_targets})
endif()

# ============================================================================
# Milestone 1B: Core Libraries (qwen4_cpu, qwen4_io, qwen4_pipelines, qwen4_runtime)
# ============================================================================
set(_qwen4_cpu_sources
    src/cpu/worker_pool.cpp
    src/cpu/avx2_nvfp4_q4.cpp
    src/cpu/avx2_cold3p5_q4.cpp
    src/cpu/qsa_nvfp4_kv.cpp
)
set(_qwen4_cpu_existing "")
foreach(_src IN LISTS _qwen4_cpu_sources)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
        list(APPEND _qwen4_cpu_existing "${_src}")
    endif()
endforeach()
if(_qwen4_cpu_existing)
    add_library(qwen4_cpu STATIC ${_qwen4_cpu_existing})
    target_include_directories(qwen4_cpu PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(qwen4_cpu PUBLIC qwen4_abi Threads::Threads)
endif()

set(_qwen4_io_sources
    src/io/q4k_reader.cpp
    src/io/uring_pool.cpp
    src/io/engram_io.cpp
    src/io/kvc_io.cpp
)
set(_qwen4_io_existing "")
foreach(_src IN LISTS _qwen4_io_sources)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
        list(APPEND _qwen4_io_existing "${_src}")
    endif()
endforeach()
if(_qwen4_io_existing)
    add_library(qwen4_io STATIC ${_qwen4_io_existing})
    target_include_directories(qwen4_io PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(qwen4_io PUBLIC qwen4_abi Threads::Threads PkgConfig::LIBURING)
    if(TARGET qwen4_cpu)
        target_link_libraries(qwen4_io PUBLIC qwen4_cpu)
    endif()
endif()

set(_qwen4_pipelines_sources
    src/gpu/pipelines/pipeline_compiler.cpp
    src/gpu/pipelines/startup_selftest.cpp
    src/gpu/pipelines/single_layer_pipelines.cpp
    src/gpu/pipelines/decode_graph_pipelines.cpp
    src/gpu/pipelines/prefill_pipelines.cpp
)
set(_qwen4_pipelines_existing "")
foreach(_src IN LISTS _qwen4_pipelines_sources)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
        list(APPEND _qwen4_pipelines_existing "${_src}")
    endif()
endforeach()
if(_qwen4_pipelines_existing)
    add_library(qwen4_pipelines STATIC ${_qwen4_pipelines_existing})
    target_include_directories(qwen4_pipelines PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(qwen4_pipelines PUBLIC qwen4_abi Vulkan::Vulkan Threads::Threads)
    if(TARGET qwen4_shaders_1b)
        add_dependencies(qwen4_pipelines qwen4_shaders_1b)
    endif()
    if(TARGET qwen4_shaders_1c)
        add_dependencies(qwen4_pipelines qwen4_shaders_1c)
    endif()
    if(TARGET qwen4_shaders_1d)
        add_dependencies(qwen4_pipelines qwen4_shaders_1d)
    endif()
    if(TARGET qwen4_shaders_2a)
        add_dependencies(qwen4_pipelines qwen4_shaders_2a)
    endif()
endif()

set(_qwen4_runtime_sources
    src/runtime/preflight.cpp
    src/runtime/vk_context.cpp
    src/runtime/vram_arena.cpp
    src/runtime/staging_ring.cpp
    src/runtime/rebar_mailbox.cpp
    src/runtime/ert_manifest.cpp
    src/runtime/ert_table.cpp
    src/runtime/layer_executor.cpp
    src/runtime/decode_scheduler.cpp
    src/runtime/prefill_orchestrator.cpp
    src/runtime/promo_prefetch.cpp
    src/runtime/mtp_orchestrator.cpp
    src/runtime/prompt_lookup.cpp
    src/server/sampler.cpp
)
set(_qwen4_runtime_existing "")
foreach(_src IN LISTS _qwen4_runtime_sources)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${_src}")
        list(APPEND _qwen4_runtime_existing "${_src}")
    endif()
endforeach()
if(_qwen4_runtime_existing)
    add_library(qwen4_runtime STATIC ${_qwen4_runtime_existing})
    target_include_directories(qwen4_runtime PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(qwen4_runtime PUBLIC qwen4_abi Vulkan::Vulkan Threads::Threads PkgConfig::LIBURING)
    if(TARGET qwen4_cpu)
        target_link_libraries(qwen4_runtime PUBLIC qwen4_cpu)
    endif()
    if(TARGET qwen4_io)
        target_link_libraries(qwen4_runtime PUBLIC qwen4_io)
    endif()
    if(TARGET qwen4_pipelines)
        target_link_libraries(qwen4_runtime PUBLIC qwen4_pipelines)
    endif()
endif()

# ============================================================================
# Milestone 1B: selftest_1b Executable & CTest (-L 1B)
# ============================================================================
if(EXISTS "${CMAKE_SOURCE_DIR}/src/runtime/selftest_1b_main.cpp" AND TARGET qwen4_runtime)
    add_executable(selftest_1b src/runtime/selftest_1b_main.cpp)
    target_link_libraries(selftest_1b PRIVATE qwen4_runtime)
    if(TARGET qwen4_shaders_1b)
        add_dependencies(selftest_1b qwen4_shaders_1b)
    endif()
    if(BUILD_TESTING)
        add_test(NAME selftest_1b COMMAND selftest_1b)
        set_tests_properties(selftest_1b PROPERTIES LABELS "1B")
    endif()
endif()

# ============================================================================
# Milestone 1B: Parity Tests (tests/parity/) & CTest (-L 1B)
# ============================================================================
if(BUILD_TESTING)
    set(_qwen4_1b_parity_tests
        test_quant_avx2_parity
        test_q4_pack_roundtrip
        test_engram_hash_cpu_parity
        test_qsa_nvfp4_kv_cpu_parity
    )
    foreach(_tname IN LISTS _qwen4_1b_parity_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_cpu AND TARGET qwen4_io)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_cpu qwen4_io qwen4_abi Threads::Threads)
            if(TARGET q4_packer_core)
                target_link_libraries("${_tname}" PRIVATE q4_packer_core)
            endif()
            if(TARGET q4_packer)
                target_compile_definitions("${_tname}" PRIVATE
                    QWEN4_PACKER_BIN="$<TARGET_FILE:q4_packer>"
                    QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                )
            endif()
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1B")
        endif()
    endforeach()

    # ========================================================================
    # Milestone 1C: Dual Single-Layer End-to-End Parity Tests (-L 1C)
    # ========================================================================
    set(_qwen4_1c_parity_tests
        test_slice_a_deltanet_engram_parity
        test_slice_b_qsa_parity
    )
    foreach(_tname IN LISTS _qwen4_1c_parity_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET q4_packer_core)
                target_link_libraries("${_tname}" PRIVATE q4_packer_core)
            endif()
            if(TARGET qwen4_shaders_1b)
                add_dependencies("${_tname}" qwen4_shaders_1b)
            endif()
            if(TARGET qwen4_shaders_1c)
                add_dependencies("${_tname}" qwen4_shaders_1c)
            endif()
            target_compile_definitions("${_tname}" PRIVATE
                QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            )
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1C")
        endif()
    endforeach()
endif()

# ============================================================================
# Milestone 1D: qwen4_decode CLI Executable (src/cli/qwen4_cli_main.cpp)
# ============================================================================
set(_qwen4_cli_src "")
if(EXISTS "${CMAKE_SOURCE_DIR}/src/cli/qwen4_cli_main.cpp")
    set(_qwen4_cli_src "${CMAKE_SOURCE_DIR}/src/cli/qwen4_cli_main.cpp")
elseif(EXISTS "${CMAKE_SOURCE_DIR}/src/runtime/qwen4_cli_main.cpp")
    set(_qwen4_cli_src "${CMAKE_SOURCE_DIR}/src/runtime/qwen4_cli_main.cpp")
endif()

if(_qwen4_cli_src AND TARGET qwen4_runtime)
    add_executable(qwen4_decode "${_qwen4_cli_src}")
    target_link_libraries(qwen4_decode PRIVATE qwen4_runtime)
    if(TARGET q4_packer_core)
        target_link_libraries(qwen4_decode PRIVATE q4_packer_core)
    endif()
    if(TARGET qwen4_shaders_1b)
        add_dependencies(qwen4_decode qwen4_shaders_1b)
    endif()
    if(TARGET qwen4_shaders_1c)
        add_dependencies(qwen4_decode qwen4_shaders_1c)
    endif()
    if(TARGET qwen4_shaders_1d)
        add_dependencies(qwen4_decode qwen4_shaders_1d)
    endif()
    target_compile_definitions(qwen4_decode PRIVATE
        QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
endif()

# ============================================================================
# Phase 2B — Slice 1 & 2: CPU-Only Server Core Library & 2B_CPU Tests (-L 2B_CPU)
# ============================================================================
add_library(qwen4_server_core STATIC
    src/server/sampler.cpp
    src/server/server_settings.cpp
    src/server/qwen4_tokenizer.cpp
    src/server/qwen4_prompt.cpp
    src/server/qwen4_output_parser.cpp
    src/server/session_cache.cpp
    src/server/http_server.cpp
)
target_include_directories(qwen4_server_core PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(qwen4_server_core PUBLIC qwen4_abi Threads::Threads PkgConfig::PCRE2_8)

if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_server_settings.cpp")
    add_executable(test_server_settings "${CMAKE_SOURCE_DIR}/tests/server/test_server_settings.cpp")
    target_link_libraries(test_server_settings PRIVATE qwen4_server_core)
    add_test(NAME test_server_settings COMMAND test_server_settings)
    set_tests_properties(test_server_settings PROPERTIES LABELS "2B_CPU")
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_qwen4_encoder_parser.cpp")
    add_executable(test_qwen4_encoder_parser "${CMAKE_SOURCE_DIR}/tests/server/test_qwen4_encoder_parser.cpp")
    target_link_libraries(test_qwen4_encoder_parser PRIVATE qwen4_server_core)
    target_compile_definitions(test_qwen4_encoder_parser PRIVATE
        QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME test_qwen4_encoder_parser COMMAND test_qwen4_encoder_parser)
    set_tests_properties(test_qwen4_encoder_parser PROPERTIES
        LABELS "2B_CPU"
        SKIP_RETURN_CODE 77
    )
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_prefix_cache_fsm.cpp")
    add_executable(test_prefix_cache_fsm "${CMAKE_SOURCE_DIR}/tests/server/test_prefix_cache_fsm.cpp")
    target_link_libraries(test_prefix_cache_fsm PRIVATE qwen4_server_core)
    add_test(NAME test_prefix_cache_fsm COMMAND test_prefix_cache_fsm)
    set_tests_properties(test_prefix_cache_fsm PROPERTIES LABELS "2B_CPU")
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_http_sse_contract.cpp")
    add_executable(test_http_sse_contract "${CMAKE_SOURCE_DIR}/tests/server/test_http_sse_contract.cpp")
    target_link_libraries(test_http_sse_contract PRIVATE qwen4_server_core)
    add_test(NAME test_http_sse_contract COMMAND test_http_sse_contract)
    set_tests_properties(test_http_sse_contract PROPERTIES
        LABELS "2B_CPU"
        SKIP_RETURN_CODE 77
    )
endif()

# ============================================================================
# Phase 2B — Slice 3: qwen4_serve Binary & Live RX 7600 Smoke Test (-L 2B_LIVE)
# ============================================================================
if(EXISTS "${CMAKE_SOURCE_DIR}/src/cli/qwen4_serve_main.cpp" AND TARGET qwen4_runtime)
    add_executable(qwen4_serve
        src/cli/qwen4_serve_main.cpp
        src/server/live_engine_backend.cpp
    )
    target_link_libraries(qwen4_serve PRIVATE qwen4_runtime qwen4_server_core)
    if(TARGET qwen4_shaders_1b)
        add_dependencies(qwen4_serve qwen4_shaders_1b)
    endif()
    if(TARGET qwen4_shaders_1c)
        add_dependencies(qwen4_serve qwen4_shaders_1c)
    endif()
    if(TARGET qwen4_shaders_1d)
        add_dependencies(qwen4_serve qwen4_shaders_1d)
    endif()
    if(TARGET qwen4_shaders_2a)
        add_dependencies(qwen4_serve qwen4_shaders_2a)
    endif()
    if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_serve_live_smoke.py")
        add_test(
            NAME test_2b_serve_live_smoke
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/server/test_serve_live_smoke.py"
                    --serve-bin "$<TARGET_FILE:qwen4_serve>"
        )
        set_tests_properties(test_2b_serve_live_smoke PROPERTIES
            LABELS "2B_LIVE"
            SKIP_RETURN_CODE 77
            ENVIRONMENT "RADV_EXPERIMENTAL=transfer_queue"
            TIMEOUT 420
        )
    endif()
endif()

# ============================================================================
# Phase 2B: Server Sampler Math & Zero-Allocation Gate (-L 2B_CPU)
# ============================================================================
if(BUILD_TESTING AND EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_sampler_math.cpp" AND TARGET qwen4_runtime)
    add_executable(test_sampler_math "${CMAKE_SOURCE_DIR}/tests/server/test_sampler_math.cpp")
    target_include_directories(test_sampler_math PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(test_sampler_math PRIVATE qwen4_runtime)
    add_test(NAME test_sampler_math COMMAND test_sampler_math)
    set_tests_properties(test_sampler_math PROPERTIES LABELS "2B_CPU")
    if(EXISTS "${CMAKE_SOURCE_DIR}/tests/server/test_tty_two_turn_smoke.py" AND TARGET qwen4_decode)
        add_test(
            NAME test_2b_tty_two_turn_smoke
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/server/test_tty_two_turn_smoke.py"
                    --decode-bin "$<TARGET_FILE:qwen4_decode>"
        )
        set_tests_properties(test_2b_tty_two_turn_smoke PROPERTIES
            LABELS "2B_LIVE"
            SKIP_RETURN_CODE 77
            ENVIRONMENT "RADV_EXPERIMENTAL=transfer_queue"
            TIMEOUT 420
        )
    endif()
endif()

# ============================================================================
# Milestone 1D: Full 40-Layer Real-Weight Parity, MTP, .kvc v2 & Wayland Tests (-L 1D)
# ============================================================================
if(BUILD_TESTING)
    set(_qwen4_1d_parity_tests
        test_full_40layer_parity
        test_mtp4_and_kvc_v2_parity
        test_wayland_resskip_and_trace
    )
    foreach(_tname IN LISTS _qwen4_1d_parity_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET q4_packer_core)
                target_link_libraries("${_tname}" PRIVATE q4_packer_core)
            endif()
            if(TARGET qwen4_shaders_1b)
                add_dependencies("${_tname}" qwen4_shaders_1b)
            endif()
            if(TARGET qwen4_shaders_1c)
                add_dependencies("${_tname}" qwen4_shaders_1c)
            endif()
            if(TARGET qwen4_shaders_1d)
                add_dependencies("${_tname}" qwen4_shaders_1d)
            endif()
            target_compile_definitions("${_tname}" PRIVATE
                QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            )
            if(TARGET qwen4_decode)
                target_compile_definitions("${_tname}" PRIVATE
                    QWEN4_DECODE_BIN="$<TARGET_FILE:qwen4_decode>"
                )
            endif()
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1D")
        endif()
    endforeach()

    # ========================================================================
    # Milestone 1E: Decode Speed, ACO ISA Audit & 0-ULP Parity Harness (-L 1E)
    # ========================================================================
    set(_qwen4_1e_parity_tests
        test_1e_decode_speed_and_parity
    )
    foreach(_tname IN LISTS _qwen4_1e_parity_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET q4_packer_core)
                target_link_libraries("${_tname}" PRIVATE q4_packer_core)
            endif()
            if(TARGET qwen4_shaders_1b)
                add_dependencies("${_tname}" qwen4_shaders_1b)
            endif()
            if(TARGET qwen4_shaders_1c)
                add_dependencies("${_tname}" qwen4_shaders_1c)
            endif()
            if(TARGET qwen4_shaders_1d)
                add_dependencies("${_tname}" qwen4_shaders_1d)
            endif()
            target_compile_definitions("${_tname}" PRIVATE
                QWEN4_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            )
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1E")
        endif()
    endforeach()

    # ========================================================================
    # Milestone 1F: Option C-HQ3 Manifest, Dual-Format UringPool & ERT Tests (-L 1F)
    # ========================================================================
    set(_qwen4_1f_tests
        test_1f_abi_and_pool
        test_1f_allocator_and_50tps_gate
    )
    foreach(_tname IN LISTS _qwen4_1f_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET qwen4_shaders_1b)
                add_dependencies("${_tname}" qwen4_shaders_1b)
            endif()
            if(TARGET qwen4_shaders_1c)
                add_dependencies("${_tname}" qwen4_shaders_1c)
            endif()
            if(TARGET qwen4_shaders_1d)
                add_dependencies("${_tname}" qwen4_shaders_1d)
            endif()
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1F")
        endif()
    endforeach()

    # ========================================================================
    # Milestone 1G: CPU MoE vpmaddubsw + GPU Planar Q8_0_BLK32 Gates (-L 1G)
    # ========================================================================
    set(_qwen4_1g_tests
        test_1g_cpu_int8_parity_and_speed
        test_1g_dense_q8_gpu_parity
        test_1g_moe_nvfp4_and_router
        test_1g_dense8_50tps_gate
        test_elastic_vram_arena
    )
    foreach(_tname IN LISTS _qwen4_1g_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET qwen4_shaders_1b)
                add_dependencies("${_tname}" qwen4_shaders_1b)
            endif()
            if(TARGET qwen4_shaders_1c)
                add_dependencies("${_tname}" qwen4_shaders_1c)
            endif()
            if(TARGET qwen4_shaders_1d)
                add_dependencies("${_tname}" qwen4_shaders_1d)
            endif()
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "1G")
        endif()
    endforeach()

    # ========================================================================
    # Phase 2A Slice 1: Prefill Core Kernels Parity, ACO ISA & Cold-GDDR6 Gate (-L 2A)
    # ========================================================================
    set(_qwen4_2a_tests
        test_2a_prefill_core_kernels
        test_2a_qsa_prefill_parity
        test_2a_40layer_prefill_parity
    )
    foreach(_tname IN LISTS _qwen4_2a_tests)
        set(_tsrc "${CMAKE_SOURCE_DIR}/tests/parity/${_tname}.cpp")
        if(EXISTS "${_tsrc}" AND TARGET qwen4_runtime)
            add_executable("${_tname}" "${_tsrc}")
            target_include_directories("${_tname}" PRIVATE
                "${CMAKE_SOURCE_DIR}/tests/parity"
                "${CMAKE_SOURCE_DIR}/src"
            )
            target_link_libraries("${_tname}" PRIVATE qwen4_runtime)
            if(TARGET qwen4_shaders_2a)
                add_dependencies("${_tname}" qwen4_shaders_2a)
            endif()
            add_test(NAME "${_tname}" COMMAND "${_tname}")
            set_tests_properties("${_tname}" PROPERTIES LABELS "2A")
        endif()
    endforeach()

    # Phase 2A Slice 4B: Long-Prefill (4k/32k/264k) & .kvc v2 Exit Gate (-L 2A_LONG)
    if(EXISTS "${CMAKE_SOURCE_DIR}/tests/parity/test_2a_264k_prefill_gate.cpp" AND TARGET qwen4_runtime)
        add_executable(test_2a_264k_prefill_gate "${CMAKE_SOURCE_DIR}/tests/parity/test_2a_264k_prefill_gate.cpp")
        target_include_directories(test_2a_264k_prefill_gate PRIVATE
            "${CMAKE_SOURCE_DIR}/tests/parity"
            "${CMAKE_SOURCE_DIR}/src"
        )
        target_link_libraries(test_2a_264k_prefill_gate PRIVATE qwen4_runtime)
        if(TARGET qwen4_shaders_2a)
            add_dependencies(test_2a_264k_prefill_gate qwen4_shaders_2a)
        endif()
        add_test(NAME test_2a_264k_prefill_gate COMMAND test_2a_264k_prefill_gate)
        set_tests_properties(test_2a_264k_prefill_gate PROPERTIES LABELS "2A_LONG")
    endif()
endif()
