cmake_minimum_required(VERSION 3.24)
project(arcangel CXX)

# ArcAngel: Inkling 2 Mini inference engine for Intel Arc Battlemage (Xe2) cards, SYCL on Level Zero.
# Configure with the oneAPI compiler (install.sh does this for you):
#   source /opt/intel/oneapi/setvars.sh
#   cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DINK_AOT_TARGETS=bmg_g21

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # inkcore also goes into libinkling.so

# Ahead-of-time compile so there is no kernel JIT at start-up (needs ocloc, from intel-graphics-compiler).
# bmg_g21: Arc B570, B580, Pro B50, Pro B60. bmg_g31: Arc Pro B70. Several: "bmg_g21,bmg_g31".
# INK_AOT=OFF builds portable SPIR-V that is JIT-compiled on first use (slow first start).
option(INK_AOT "Compile kernels ahead of time" ON)
set(INK_AOT_TARGETS "bmg_g21" CACHE STRING "Battlemage chips to compile for (bmg_g21, bmg_g31, comma separated)")

set(INK_SYCL_FLAGS -fsycl)
if(INK_AOT)
  string(REPLACE "," ";" _ink_targets "${INK_AOT_TARGETS}")
  list(TRANSFORM _ink_targets PREPEND "intel_gpu_")
  list(JOIN _ink_targets "," _ink_targets)
  list(APPEND INK_SYCL_FLAGS -fsycl-targets=${_ink_targets})
endif()
# The device link compiles the GPU code in several modules, one ocloc after the other unless told otherwise: this many
# at once (each takes a few GB of RAM; default: the CPU's threads, at most 8)
include(ProcessorCount)
ProcessorCount(_ink_ncpu)
if(_ink_ncpu EQUAL 0 OR _ink_ncpu GREATER 8)
  set(_ink_ncpu 8)
endif()
set(INK_LINK_JOBS "${_ink_ncpu}" CACHE STRING "GPU code modules compiled at once when linking (0: one at a time)")
set(INK_SYCL_LINK_FLAGS ${INK_SYCL_FLAGS})
if(INK_LINK_JOBS GREATER 1)
  list(APPEND INK_SYCL_LINK_FLAGS -fsycl-max-parallel-link-jobs=${INK_LINK_JOBS})
endif()
# how the GPU code is split into modules (auto, per_source, per_kernel; empty: the compiler's default)
set(INK_DEVICE_SPLIT "per_kernel" CACHE STRING "GPU code modules: auto, per_source, per_kernel or empty")
if(INK_DEVICE_SPLIT)
  list(APPEND INK_SYCL_FLAGS -fsycl-device-code-split=${INK_DEVICE_SPLIT})
  list(APPEND INK_SYCL_LINK_FLAGS -fsycl-device-code-split=${INK_DEVICE_SPLIT})
endif()

# Development: inkcore as a shared library, so the GPU code is compiled once per change instead of once per
# executable that links it (each test / bench program re-ran the whole device compile with the static library).
option(INK_CORE_SHARED "Build inkcore as a shared library (faster rebuilds for development)" OFF)
if(INK_CORE_SHARED)
  set(_ink_core_kind SHARED)
else()
  set(_ink_core_kind STATIC)
endif()
add_library(inkcore ${_ink_core_kind}
  src/gguf_file.cpp
  src/device.cpp
  src/model.cpp
)
target_include_directories(inkcore PUBLIC src)
target_compile_options(inkcore PUBLIC ${INK_SYCL_FLAGS} -Wall -Wextra)
if(INK_AOT AND INK_AOT_TARGETS STREQUAL "lnl_m")
  # 8-core Lunar Lake: lower register pressure in k_gate_up_r (INK_GUR=2) and 32 KB SLM tiles
  # in prefill GEMMs (INK_GR=64, INK_XT=64 -> 4 work-groups/Xe-core)
  target_compile_definitions(inkcore PRIVATE INK_GUR=2 INK_GR=64 INK_XT=64)
endif()
target_link_options(inkcore PUBLIC ${INK_SYCL_LINK_FLAGS})
# int8 dot products as the packed SPIR-V instruction: sycl::ext::oneapi::dot_acc is byte-wise C++ that IGC
# turns into dp4a plus 4 byte moves per operand (decode expert gate-up -13..27%, bit-identical results)
option(INK_SPV_DOT "int8 dot products through SPV_KHR_integer_dot_product" ON)
if(INK_SPV_DOT)
  target_compile_definitions(inkcore PUBLIC INK_SPV_DOT)
  # one -Xspirv-translator=<target> per device target: with several (the release image builds bmg_g21, bmg_g31 and
  # lnl_m) icpx refuses the untargeted form
  if(INK_AOT)
    string(REPLACE "," ";" _ink_spv_targets "${INK_AOT_TARGETS}")
    list(TRANSFORM _ink_spv_targets PREPEND "intel_gpu_")
  else()
    set(_ink_spv_targets spir64)
  endif()
  foreach(_t IN LISTS _ink_spv_targets)
    target_link_options(inkcore PUBLIC "SHELL:-Xspirv-translator=${_t} -spirv-ext=+SPV_KHR_integer_dot_product")
  endforeach()
endif()
# Prompt GEMMs through oneMKL (2.7x faster prompt reading): on when oneMKL's SYCL BLAS is found (install.sh installs it;
# -DINK_MKL=OFF builds without it). The library's directory goes into the run path, so it loads without setvars.sh.
file(GLOB _ink_mkl_versions /opt/intel/oneapi/mkl/*/lib)  # without setvars.sh (e.g. the Docker build)
find_library(INK_MKL_SYCL_BLAS mkl_sycl_blas HINTS $ENV{MKLROOT}/lib /opt/intel/oneapi/mkl/latest/lib ${_ink_mkl_versions})
if(INK_MKL_SYCL_BLAS)
  set(_ink_mkl_default ON)
else()
  set(_ink_mkl_default OFF)
endif()
option(INK_MKL "Prompt GEMMs through oneMKL" ${_ink_mkl_default})
if(INK_MKL)
  if(NOT INK_MKL_SYCL_BLAS)
    message(FATAL_ERROR "INK_MKL=ON but oneMKL's SYCL BLAS (libmkl_sycl_blas) was not found: install oneMKL or set MKLROOT")
  endif()
  get_filename_component(_ink_mkl_dir "${INK_MKL_SYCL_BLAS}" DIRECTORY)
  get_filename_component(_ink_mkl_root "${_ink_mkl_dir}" DIRECTORY)
  target_include_directories(inkcore PUBLIC "${_ink_mkl_root}/include")  # without setvars.sh there is no CPATH
  target_compile_definitions(inkcore PUBLIC INK_MKL)
  target_link_directories(inkcore PUBLIC "${_ink_mkl_dir}")
  target_link_libraries(inkcore PUBLIC mkl_sycl_blas mkl_intel_ilp64 mkl_sequential mkl_core)
  target_link_options(inkcore PUBLIC "-Wl,-rpath,${_ink_mkl_dir}")
  message(STATUS "oneMKL prompt path: on (${_ink_mkl_dir})")
else()
  message(STATUS "oneMKL prompt path: off")
endif()

add_executable(ink-probe tools/probe.cpp)
target_link_libraries(ink-probe PRIVATE inkcore)

target_sources(inkcore PRIVATE src/qwen4.cpp src/qwen4_cpu.cpp src/qwen4_tp.cpp src/engine.cpp src/fast.cpp src/prefill.cpp src/verify.cpp src/dspark.cpp src/dflash2.cpp src/sample.cpp src/cpu_experts.cpp src/tp_engine.cpp)

add_executable(test-forward tests/test_forward.cpp)
target_link_libraries(test-forward PRIVATE inkcore)

# Developer tests against llama.cpp (needs a llama.cpp build with the Inkling support, from source). The
# tests compare the engine against llama.cpp's CPU code, value for value. Off for normal installs.
option(INK_LLAMA_TESTS "Build test-dequant and ref-dump against a llama.cpp build" OFF)
if(INK_LLAMA_TESTS)
  set(INK_LLAMA_DIR "$ENV{HOME}/.local/src/llama.cpp-inkling" CACHE PATH "llama.cpp tree used as the reference")
  set(INK_LLAMA_LIBDIR "${INK_LLAMA_DIR}/build-vk/bin" CACHE PATH "directory holding its libggml-base.so")
  set(_llama_libs ${INK_LLAMA_LIBDIR}/libllama.so ${INK_LLAMA_LIBDIR}/libggml-base.so ${INK_LLAMA_LIBDIR}/libggml.so)

  add_executable(test-dequant tests/test_dequant.cpp)
  target_include_directories(test-dequant PRIVATE ${INK_LLAMA_DIR}/ggml/include)
  target_link_libraries(test-dequant PRIVATE inkcore ${INK_LLAMA_LIBDIR}/libggml-base.so)
  set_target_properties(test-dequant PROPERTIES BUILD_RPATH ${INK_LLAMA_LIBDIR})

  # llama.cpp on the CPU as the per-layer answer key (plain C++, no SYCL). Must stay CPU-only.
  add_executable(ref-dump tools/ref_dump.cpp)
  target_include_directories(ref-dump PRIVATE ${INK_LLAMA_DIR}/include ${INK_LLAMA_DIR}/ggml/include)
  target_link_libraries(ref-dump PRIVATE ${_llama_libs})
  set_target_properties(ref-dump PROPERTIES BUILD_RPATH ${INK_LLAMA_LIBDIR})

  # rewrites chosen tensors of a GGUF in another format (tests formats of bigger quants on a small card)
  add_executable(gguf-retype tests/gguf_retype.cpp)
  target_include_directories(gguf-retype PRIVATE ${INK_LLAMA_DIR}/include ${INK_LLAMA_DIR}/ggml/include)
  target_link_libraries(gguf-retype PRIVATE ${_llama_libs})
  set_target_properties(gguf-retype PROPERTIES BUILD_RPATH ${INK_LLAMA_LIBDIR})
endif()

add_executable(bench-qwen4 tools/bench_qwen4.cpp)
target_link_libraries(bench-qwen4 PRIVATE inkcore)

add_executable(test-qwen4 tests/test_qwen4.cpp)
target_link_libraries(test-qwen4 PRIVATE inkcore)

add_executable(test-tp tests/test_tp.cpp)
target_link_libraries(test-tp PRIVATE inkcore)

add_executable(test-link tests/test_link.cpp)
target_link_libraries(test-link PRIVATE inkcore)

add_executable(test-shard tests/test_shard.cpp)
target_link_libraries(test-shard PRIVATE inkcore)

add_executable(test-verify tests/test_verify.cpp)
target_link_libraries(test-verify PRIVATE inkcore)

add_executable(test-dspark tests/test_dspark.cpp)
target_link_libraries(test-dspark PRIVATE inkcore)

add_executable(dump-taps tests/dump_taps.cpp)
target_link_libraries(dump-taps PRIVATE inkcore)
add_executable(route-stats tests/route_stats.cpp)
target_link_libraries(route-stats PRIVATE inkcore)

add_executable(bench-spec tools/bench_spec.cpp)
target_link_libraries(bench-spec PRIVATE inkcore)

add_executable(bench-cpu-experts tests/bench_cpu_experts.cpp)
target_link_libraries(bench-cpu-experts PRIVATE inkcore)

add_executable(bench-decode tools/bench_decode.cpp)
target_link_libraries(bench-decode PRIVATE inkcore)

add_executable(bench-prefill tools/bench_prefill.cpp)
target_link_libraries(bench-prefill PRIVATE inkcore)

# C API for the serving layer
add_library(inkling SHARED src/capi.cpp)
target_link_libraries(inkling PRIVATE inkcore)

add_executable(prefill-logits tools/prefill_logits.cpp)
target_link_libraries(prefill-logits PRIVATE inkcore)
