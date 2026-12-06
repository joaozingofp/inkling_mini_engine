# ============================================================================
# Qwen4-35B-A3B Compiler & Warning Policy (IMPLEMENTATION_PLAN_QWEN4.md §0.4)
# ============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Guard against explicitly banned floating-point flags (DEAD_ENDS #18, #28, #45)
set(_qwen4_banned_flags
    "-ffast-math"
    "-Ofast"
    "-ffinite-math-only"
    "-funsafe-math-optimizations"
    "-mdaz-ftz"
)

foreach(_flag IN LISTS _qwen4_banned_flags)
    if("${CMAKE_CXX_FLAGS}" MATCHES "${_flag}" OR "${CMAKE_C_FLAGS}" MATCHES "${_flag}")
        message(FATAL_ERROR "Banned compiler flag detected: ${_flag}. IEEE NaN/INF and 0-ULP determinism require strict FP semantics.")
    endif()
endforeach()

add_library(qwen4_compile_options INTERFACE)

target_compile_options(qwen4_compile_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:
        -Wall
        -Wextra
        -Werror
        -Wno-missing-field-initializers
        -O3
        -march=znver3
        -mavx2
        -mfma
        -mf16c
        -msse4.2
    >
    $<$<COMPILE_LANGUAGE:C>:
        -Wall
        -Wextra
        -Werror
        -Wno-missing-field-initializers
        -O3
        -march=znver3
        -mavx2
        -mfma
        -mf16c
        -msse4.2
    >
)
