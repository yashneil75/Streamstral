llama_add_compile_flags()
find_package(Threads REQUIRED)

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE llama llama-common)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE llama-common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Hosted CI (.github/workflows/ci.yml) builds inferssd-ci-tests and runs `ctest -L ci` on Linux, macOS and Windows.
# inferssd_ci_test(<executable target> <test>...) adds tests to it on every OS that registers them; call it next to
# their add_test. Tests that need a GPU, a model, the network or hardware a hosted runner lacks stay out.
add_custom_target(inferssd-ci-tests)
function(inferssd_ci_test target)
    add_dependencies(inferssd-ci-tests ${target})
    set_property(TEST ${ARGN} APPEND PROPERTY LABELS ci)
endfunction()

add_executable(test-qwen4-tokenizer test-qwen4-tokenizer.cpp)
target_link_libraries(test-qwen4-tokenizer PRIVATE llama ggml-base)
add_test(NAME qwen4_tokenizer COMMAND test-qwen4-tokenizer)
set_property(TEST qwen4_tokenizer PROPERTY LABELS unit)
inferssd_ci_test(test-qwen4-tokenizer qwen4_tokenizer)

add_executable(test-qwen4-dspark test-qwen4-dspark.cpp)
target_include_directories(test-qwen4-dspark PRIVATE ../src)
target_link_libraries(test-qwen4-dspark PRIVATE llama llama-common ggml-base)
if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER AND NOT EMSCRIPTEN)
    target_include_directories(test-qwen4-dspark PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-qwen4-dspark PRIVATE server-context)
    target_compile_definitions(test-qwen4-dspark PRIVATE INFERSD_TEST_WITH_SERVER)
endif ()
add_test(NAME qwen4_dspark COMMAND test-qwen4-dspark)
set_property(TEST qwen4_dspark PROPERTY LABELS unit)
inferssd_ci_test(test-qwen4-dspark qwen4_dspark)

# Not on Windows: exercises llama's internal graph-builder classes not exported by llama.dll.
if (UNIX)
    add_executable(test-qwen4-qsa-graph test-qwen4-qsa-graph.cpp)
    target_include_directories(test-qwen4-qsa-graph PRIVATE ../src ../ggml/src)
    target_link_libraries(test-qwen4-qsa-graph PRIVATE llama ggml ggml-base)
    add_test(NAME qwen4_qsa_graph COMMAND test-qwen4-qsa-graph)
    foreach (mode IN ITEMS fused tiled)
        add_test(NAME qwen4_prefill_scheduler_${mode} COMMAND test-qwen4-qsa-graph --prefill-admission)
    endforeach()
    set_tests_properties(qwen4_prefill_scheduler_fused PROPERTIES ENVIRONMENT "GGML_FA_SPARSE_IDX=1")
    set_tests_properties(qwen4_prefill_scheduler_tiled PROPERTIES ENVIRONMENT "GGML_FA_SPARSE_IDX=0")
    set(qwen4_graph_tests qwen4_qsa_graph qwen4_prefill_scheduler_fused qwen4_prefill_scheduler_tiled)
    set_property(TEST ${qwen4_graph_tests} PROPERTY LABELS unit)
    inferssd_ci_test(test-qwen4-qsa-graph ${qwen4_graph_tests})
endif ()

add_executable(test-deepseek4-hash-moe test-deepseek4-hash-moe.cpp)
target_link_libraries(test-deepseek4-hash-moe PRIVATE llama ggml ggml-base)
add_test(NAME deepseek4_hash_moe COMMAND test-deepseek4-hash-moe)
set_property(TEST deepseek4_hash_moe PROPERTY LABELS unit)
inferssd_ci_test(test-deepseek4-hash-moe deepseek4_hash_moe)

add_executable(test-q2_0 test-q2_0.cpp)
target_include_directories(test-q2_0 PRIVATE ../ggml/src)
target_link_libraries(test-q2_0 PRIVATE ggml-cpu ggml-base)
add_test(NAME q2_0 COMMAND test-q2_0)
set_property(TEST q2_0 PROPERTY LABELS unit)
inferssd_ci_test(test-q2_0 q2_0)

# The standard the engine's sources are written for, whatever the compiler's default (test-cxx-standard.cpp).
add_executable(test-cxx-standard ssd/test-cxx-standard.cpp)
add_test(NAME cxx_standard COMMAND test-cxx-standard)
set_property(TEST cxx_standard PROPERTY LABELS unit)
inferssd_ci_test(test-cxx-standard cxx_standard)

# The queries answered before the parser loads backends (common_params_answer_query): the real parser, compiled here with
# its backend loader turned into a tripwire, so the test needs no GPU. The parser's --license reads LICENSES, which
# llama-common does not export from its DLL on Windows, so the test compiles its own copy.
add_executable(test-ssd-backend-free-query ssd/test-backend-free-query.cpp ../common/arg.cpp ${CMAKE_BINARY_DIR}/license.cpp)
target_link_libraries(test-ssd-backend-free-query PRIVATE llama-common)
if (MSVC)
    target_compile_options(test-ssd-backend-free-query PRIVATE
        /FI${CMAKE_CURRENT_SOURCE_DIR}/ssd/backend-free-query-loader.h)
else()
    target_compile_options(test-ssd-backend-free-query PRIVATE
        -include ${CMAKE_CURRENT_SOURCE_DIR}/ssd/backend-free-query-loader.h)
endif()
set(query_absent_model ${CMAKE_CURRENT_BINARY_DIR}/absent.gguf)
add_test(NAME ssd_query_schema COMMAND test-ssd-backend-free-query --ssd-schema)
add_test(NAME ssd_query_schema_underscore COMMAND test-ssd-backend-free-query --ssd_schema)
add_test(NAME ssd_query_model_facts COMMAND test-ssd-backend-free-query --ssd-model-facts ${query_absent_model})
add_test(NAME ssd_query_hub_plan COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["draft-Model-Q4_0.gguf","lora-Model-Q4_0.gguf","Model-Q4_0.gguf"],"quant":"Q4_0","filename":"","auto_projector":false,"require_unique":true}]=])
add_test(NAME ssd_query_hub_plan_ambiguous COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["Other-Q4_0.gguf","Model-Q4_0.gguf"],"quant":"Q4_0","filename":"","auto_projector":false,"require_unique":true}]=])
add_test(NAME ssd_query_hub_plan_quant_boundary COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["F16/Model-BF16.gguf","Model-BF16.gguf","Model-F16.gguf"],"quant":"F16","filename":"","auto_projector":false}]=])
add_test(NAME ssd_query_hub_plan_rejects_adapter COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["Lora-Model-F16.gguf"],"quant":"F16","filename":"","auto_projector":false}]=])
add_test(NAME ssd_query_hub_plan_companion_generic COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["standalone-Q8_0.gguf"],"quant":"Q8_0","filename":"","auto_projector":false,"role":"draft"}]=])
add_test(NAME ssd_query_hub_plan_companion_rejects_adapter COMMAND test-ssd-backend-free-query --ssd-hub-plan
    [=[{"files":["Lora-Model-Q8_0.gguf"],"quant":"Q8_0","filename":"","auto_projector":false,"role":"draft"}]=])
add_test(NAME ssd_query_version COMMAND test-ssd-backend-free-query --version)
set_tests_properties(ssd_query_schema ssd_query_schema_underscore PROPERTIES PASS_REGULAR_EXPRESSION "InferSSD settings v1")
set_tests_properties(ssd_query_model_facts PROPERTIES PASS_REGULAR_EXPRESSION "absent[.]gguf: ")
set_tests_properties(ssd_query_hub_plan PROPERTIES PASS_REGULAR_EXPRESSION "\"model\":\\[\"Model-Q4_0[.]gguf\"\\]")
set_tests_properties(ssd_query_hub_plan_ambiguous PROPERTIES PASS_REGULAR_EXPRESSION "ambiguous GGUF selection")
set_tests_properties(ssd_query_hub_plan_quant_boundary PROPERTIES PASS_REGULAR_EXPRESSION "\"model\":\\[\"Model-F16[.]gguf\"\\]")
set_tests_properties(ssd_query_hub_plan_rejects_adapter PROPERTIES PASS_REGULAR_EXPRESSION "no F16 GGUF files")
set_tests_properties(ssd_query_hub_plan_companion_generic PROPERTIES PASS_REGULAR_EXPRESSION "\"model\":\\[\"standalone-Q8_0[.]gguf\"\\]")
set_tests_properties(ssd_query_hub_plan_companion_rejects_adapter PROPERTIES PASS_REGULAR_EXPRESSION "no Q8_0 GGUF files")
set_tests_properties(ssd_query_version PROPERTIES PASS_REGULAR_EXPRESSION "built with ")
set_tests_properties(ssd_query_schema ssd_query_schema_underscore ssd_query_model_facts
    ssd_query_hub_plan ssd_query_hub_plan_ambiguous ssd_query_hub_plan_quant_boundary
    ssd_query_hub_plan_rejects_adapter ssd_query_hub_plan_companion_generic
    ssd_query_hub_plan_companion_rejects_adapter ssd_query_version PROPERTIES
    FAIL_REGULAR_EXPRESSION "attempted to load;unexpected backend")
# with other arguments, the same options reach the parser, which loads the backends first
add_test(NAME ssd_query_option_value COMMAND test-ssd-backend-free-query --expect-backend --model --ssd-schema)
add_test(NAME ssd_query_mixed_args COMMAND test-ssd-backend-free-query --expect-backend --ssd-schema --help)
add_test(NAME ssd_query_facts_mixed COMMAND test-ssd-backend-free-query --expect-backend --ssd-model-facts absent.gguf -v)
inferssd_ci_test(test-ssd-backend-free-query
    ssd_query_schema ssd_query_schema_underscore ssd_query_model_facts
    ssd_query_hub_plan ssd_query_hub_plan_ambiguous ssd_query_hub_plan_quant_boundary
    ssd_query_hub_plan_rejects_adapter ssd_query_hub_plan_companion_generic
    ssd_query_hub_plan_companion_rejects_adapter ssd_query_version
    ssd_query_option_value ssd_query_mixed_args ssd_query_facts_mixed)

add_executable(test-moe-common-dynamic-tier ssd/test-moe-common-dynamic-tier.cpp)
target_link_libraries(test-moe-common-dynamic-tier PRIVATE Threads::Threads)
add_test(NAME moe_common_dynamic_tier COMMAND test-moe-common-dynamic-tier)
set_property(TEST moe_common_dynamic_tier PROPERTY LABELS main)
inferssd_ci_test(test-moe-common-dynamic-tier moe_common_dynamic_tier)


add_executable(test-ssd-model-adapter ssd/test-model-adapter.cpp ../src/ssd/model-adapter.cpp)
target_compile_features(test-ssd-model-adapter PRIVATE cxx_std_17)
target_include_directories(test-ssd-model-adapter PRIVATE ../src ../include)
target_link_libraries(test-ssd-model-adapter PRIVATE ggml-base)
add_test(NAME ssd_model_adapter COMMAND test-ssd-model-adapter)
set_property(TEST ssd_model_adapter PROPERTY LABELS main)
inferssd_ci_test(test-ssd-model-adapter ssd_model_adapter)

add_executable(test-sched-inplace ssd/test-sched-inplace.cpp)
target_compile_features(test-sched-inplace PRIVATE cxx_std_17)
target_include_directories(test-sched-inplace PRIVATE ../ggml/src)
target_link_libraries(test-sched-inplace PRIVATE ggml)
add_test(NAME sched_inplace COMMAND test-sched-inplace)
set_property(TEST sched_inplace PROPERTY LABELS main)
inferssd_ci_test(test-sched-inplace sched_inplace)

add_executable(test-sched-unplaceable ssd/test-sched-unplaceable.cpp)
target_compile_features(test-sched-unplaceable PRIVATE cxx_std_17)
target_include_directories(test-sched-unplaceable PRIVATE ../ggml/src)
target_link_libraries(test-sched-unplaceable PRIVATE ggml)
add_test(NAME sched_unplaceable COMMAND test-sched-unplaceable)
set_property(TEST sched_unplaceable PROPERTY LABELS main)
inferssd_ci_test(test-sched-unplaceable sched_unplaceable)

add_executable(test-sched-split-wait ssd/test-sched-split-wait.cpp)
target_compile_features(test-sched-split-wait PRIVATE cxx_std_17)
target_include_directories(test-sched-split-wait PRIVATE ../ggml/src)
target_link_libraries(test-sched-split-wait PRIVATE ggml)
add_test(NAME sched_split_wait COMMAND test-sched-split-wait)
set_property(TEST sched_split_wait PROPERTY LABELS main)
inferssd_ci_test(test-sched-split-wait sched_split_wait)

add_executable(test-sched-cpu-overlap ssd/test-sched-cpu-overlap.cpp)
target_compile_features(test-sched-cpu-overlap PRIVATE cxx_std_17)
target_include_directories(test-sched-cpu-overlap PRIVATE ../ggml/src)
target_link_libraries(test-sched-cpu-overlap PRIVATE ggml)
add_test(NAME sched_cpu_overlap COMMAND test-sched-cpu-overlap)
set_property(TEST sched_cpu_overlap PROPERTY LABELS main)
inferssd_ci_test(test-sched-cpu-overlap sched_cpu_overlap)

add_executable(test-sched-uma-zero-copy ssd/test-sched-uma-zero-copy.cpp)
target_compile_features(test-sched-uma-zero-copy PRIVATE cxx_std_17)
target_include_directories(test-sched-uma-zero-copy PRIVATE ../ggml/src)
target_link_libraries(test-sched-uma-zero-copy PRIVATE ggml)
add_test(NAME sched_uma_zero_copy COMMAND test-sched-uma-zero-copy)
set_property(TEST sched_uma_zero_copy PROPERTY LABELS main)
inferssd_ci_test(test-sched-uma-zero-copy sched_uma_zero_copy)

add_executable(test-sched-gpu-splits ssd/test-sched-gpu-splits.cpp)
target_compile_features(test-sched-gpu-splits PRIVATE cxx_std_17)
target_include_directories(test-sched-gpu-splits PRIVATE ../ggml/src)
target_link_libraries(test-sched-gpu-splits PRIVATE ggml)
add_test(NAME sched_gpu_splits COMMAND test-sched-gpu-splits)
set_property(TEST sched_gpu_splits PROPERTY LABELS main)
inferssd_ci_test(test-sched-gpu-splits sched_gpu_splits)

add_executable(test-sched-kv-stream ssd/test-sched-kv-stream.cpp)
target_compile_features(test-sched-kv-stream PRIVATE cxx_std_17)
target_include_directories(test-sched-kv-stream PRIVATE ../ggml/src)
target_link_libraries(test-sched-kv-stream PRIVATE ggml)
add_test(NAME sched_kv_stream COMMAND test-sched-kv-stream)
set_property(TEST sched_kv_stream PROPERTY LABELS main)
inferssd_ci_test(test-sched-kv-stream sched_kv_stream)

add_executable(test-sched-plan-cache ssd/test-sched-plan-cache.cpp)
target_compile_features(test-sched-plan-cache PRIVATE cxx_std_17)
target_include_directories(test-sched-plan-cache PRIVATE ../ggml/src)
target_link_libraries(test-sched-plan-cache PRIVATE ggml)
add_test(NAME sched_plan_cache COMMAND test-sched-plan-cache)
set_property(TEST sched_plan_cache PROPERTY LABELS main)
inferssd_ci_test(test-sched-plan-cache sched_plan_cache)

add_executable(test-sched-cache-placement ssd/test-sched-cache-placement.cpp)
target_compile_features(test-sched-cache-placement PRIVATE cxx_std_17)
target_include_directories(test-sched-cache-placement PRIVATE ../ggml/src)
target_link_libraries(test-sched-cache-placement PRIVATE ggml)
add_test(NAME sched_cache_placement COMMAND test-sched-cache-placement)
set_property(TEST sched_cache_placement PROPERTY LABELS main)
inferssd_ci_test(test-sched-cache-placement sched_cache_placement)

add_executable(test-node-name ssd/test-node-name.cpp)
target_compile_features(test-node-name PRIVATE cxx_std_17)
target_include_directories(test-node-name PRIVATE ../src)
target_link_libraries(test-node-name PRIVATE ggml)
add_test(NAME node_name COMMAND test-node-name)
set_property(TEST node_name PROPERTY LABELS main)
inferssd_ci_test(test-node-name node_name)

add_executable(test-gallocr-shared-size ssd/test-gallocr-shared-size.cpp)
target_compile_features(test-gallocr-shared-size PRIVATE cxx_std_17)
target_include_directories(test-gallocr-shared-size PRIVATE ../ggml/src)
target_link_libraries(test-gallocr-shared-size PRIVATE ggml)
add_test(NAME gallocr_shared_size COMMAND test-gallocr-shared-size)
set_property(TEST gallocr_shared_size PROPERTY LABELS main)
inferssd_ci_test(test-gallocr-shared-size gallocr_shared_size)

add_executable(test-gallocr-topk-moe-fusion ssd/test-gallocr-topk-moe-fusion.cpp)
target_compile_features(test-gallocr-topk-moe-fusion PRIVATE cxx_std_17)
target_include_directories(test-gallocr-topk-moe-fusion PRIVATE ../ggml/src)
target_link_libraries(test-gallocr-topk-moe-fusion PRIVATE ggml)
add_test(NAME gallocr_topk_moe_fusion COMMAND test-gallocr-topk-moe-fusion)
set_property(TEST gallocr_topk_moe_fusion PROPERTY LABELS main)
inferssd_ci_test(test-gallocr-topk-moe-fusion gallocr_topk_moe_fusion)

add_executable(test-ggml-concurrency ssd/test-ggml-concurrency.cpp ../ggml/src/ggml-metal/ggml-metal-common.cpp)
target_compile_features(test-ggml-concurrency PRIVATE cxx_std_17)
target_include_directories(test-ggml-concurrency PRIVATE ../ggml/src ../ggml/src/ggml-metal)
target_link_libraries(test-ggml-concurrency PRIVATE ggml-cpu ggml-base)
add_test(NAME ggml_concurrency COMMAND test-ggml-concurrency)
set_property(TEST ggml_concurrency PROPERTY LABELS main)
inferssd_ci_test(test-ggml-concurrency ggml_concurrency)

add_executable(test-gallocr-moe-fusion ssd/test-gallocr-moe-fusion.cpp)
target_compile_features(test-gallocr-moe-fusion PRIVATE cxx_std_17)
target_include_directories(test-gallocr-moe-fusion PRIVATE ../ggml/src)
target_link_libraries(test-gallocr-moe-fusion PRIVATE ggml)
add_test(NAME gallocr_moe_fusion COMMAND test-gallocr-moe-fusion)
set_property(TEST gallocr_moe_fusion PROPERTY LABELS main)
inferssd_ci_test(test-gallocr-moe-fusion gallocr_moe_fusion)

add_executable(test-ssd-runtime-policy ssd/test-ssd-runtime-policy.cpp)
target_compile_features(test-ssd-runtime-policy PRIVATE cxx_std_17)
target_compile_options(test-ssd-runtime-policy PRIVATE -ffp-contract=off)
target_include_directories(test-ssd-runtime-policy PRIVATE ../ggml/src)
add_test(NAME ssd_runtime_policy COMMAND test-ssd-runtime-policy)
set_property(TEST ssd_runtime_policy PROPERTY LABELS main)
inferssd_ci_test(test-ssd-runtime-policy ssd_runtime_policy)

add_executable(test-ssd-prefill-cost ssd/test-ssd-prefill-cost.cpp)
target_compile_features(test-ssd-prefill-cost PRIVATE cxx_std_17)
target_include_directories(test-ssd-prefill-cost PRIVATE ../ggml/src/ggml-cpu)
add_test(NAME ssd_prefill_cost COMMAND test-ssd-prefill-cost)
set_property(TEST ssd_prefill_cost PROPERTY LABELS main)
inferssd_ci_test(test-ssd-prefill-cost ssd_prefill_cost)

add_executable(test-ssd-host-gather ssd/test-ssd-host-gather.cpp)
target_compile_features(test-ssd-host-gather PRIVATE cxx_std_17)
target_include_directories(test-ssd-host-gather PRIVATE ../src ../ggml/src)
target_link_libraries(test-ssd-host-gather PRIVATE ggml-base ggml-ssd-platform)
add_test(NAME ssd_host_gather COMMAND test-ssd-host-gather)
set_property(TEST ssd_host_gather PROPERTY LABELS main)
inferssd_ci_test(test-ssd-host-gather ssd_host_gather)

add_executable(test-ssd-host-lock ssd/test-ssd-host-lock.cpp)
target_compile_features(test-ssd-host-lock PRIVATE cxx_std_17)
target_include_directories(test-ssd-host-lock PRIVATE ../ggml/src/ggml-cpu)
target_link_libraries(test-ssd-host-lock PRIVATE Threads::Threads)
add_test(NAME ssd_host_lock COMMAND test-ssd-host-lock)
set_property(TEST ssd_host_lock PROPERTY LABELS main)
inferssd_ci_test(test-ssd-host-lock ssd_host_lock)

add_executable(test-graph-lane ssd/test-graph-lane.cpp)
target_compile_features(test-graph-lane PRIVATE cxx_std_17)
target_include_directories(test-graph-lane PRIVATE ../ggml/src)
target_link_libraries(test-graph-lane PRIVATE ggml ggml-ssd)
if (NOT GGML_METAL AND NOT GGML_VULKAN)
    target_sources(test-graph-lane PRIVATE ../ggml/src/ggml-ssd/gpu/graph-lane.cpp)
    target_compile_definitions(test-graph-lane PRIVATE SSD_TEST_GRAPH_LANE_DIRECT=1)
endif()
add_test(NAME graph_lane COMMAND test-graph-lane)
# Its cases on a real GPU time that GPU's runs. The cost-fit cases on the synthetic device read a clock of
# their own and do not depend on the machine's load.
set_tests_properties(graph_lane PROPERTIES RUN_SERIAL TRUE)
# Hosted Linux and Windows runners have no GPU for the lane; the test passes there without running it.
if (APPLE)
    inferssd_ci_test(test-graph-lane graph_lane)
endif()

add_executable(test-vulkan-vram-tier ssd/test-vulkan-vram-tier.cpp)
target_compile_features(test-vulkan-vram-tier PRIVATE cxx_std_17)
target_include_directories(test-vulkan-vram-tier PRIVATE ../ggml/src ../ggml/src/ggml-ssd)
target_link_libraries(test-vulkan-vram-tier PRIVATE ggml ggml-ssd)
add_test(NAME vulkan_vram_tier COMMAND test-vulkan-vram-tier)

add_executable(test-vulkan-large-ubatch ssd/test-vulkan-large-ubatch.cpp)
target_compile_features(test-vulkan-large-ubatch PRIVATE cxx_std_17)
target_include_directories(test-vulkan-large-ubatch PRIVATE ../ggml/src)
target_link_libraries(test-vulkan-large-ubatch PRIVATE ggml)
add_test(NAME vulkan_large_ubatch COMMAND test-vulkan-large-ubatch)
set_property(TEST vulkan_large_ubatch PROPERTY LABELS main)
inferssd_ci_test(test-vulkan-large-ubatch vulkan_large_ubatch)

add_executable(test-ssd-gpu-contract ssd/test-ssd-gpu-contract.cpp)
target_compile_features(test-ssd-gpu-contract PRIVATE cxx_std_17)
target_include_directories(test-ssd-gpu-contract PRIVATE ../ggml/src ../ggml/include)
add_test(NAME ssd_gpu_contract COMMAND test-ssd-gpu-contract)
inferssd_ci_test(test-ssd-gpu-contract ssd_gpu_contract)

add_executable(test-ssd-cuda-reserve ssd/test-ssd-cuda-reserve.cpp)
target_compile_features(test-ssd-cuda-reserve PRIVATE cxx_std_17)
target_include_directories(test-ssd-cuda-reserve PRIVATE ../ggml/src)
target_link_libraries(test-ssd-cuda-reserve PRIVATE Threads::Threads)
add_test(NAME ssd_cuda_reserve COMMAND test-ssd-cuda-reserve)
inferssd_ci_test(test-ssd-cuda-reserve ssd_cuda_reserve)

add_executable(test-cuda-graph-cache ssd/test-cuda-graph-cache.cpp)
target_compile_features(test-cuda-graph-cache PRIVATE cxx_std_17)
target_include_directories(test-cuda-graph-cache PRIVATE ../ggml/src ../ggml/include)
add_test(NAME cuda_graph_cache COMMAND test-cuda-graph-cache)
set_property(TEST cuda_graph_cache PROPERTY LABELS main)
inferssd_ci_test(test-cuda-graph-cache cuda_graph_cache)

add_executable(test-cuda-moe-fusion ssd/test-cuda-moe-fusion.cpp)
target_compile_features(test-cuda-moe-fusion PRIVATE cxx_std_17)
target_include_directories(test-cuda-moe-fusion PRIVATE ../ggml/src ../ggml/include)
add_test(NAME cuda_moe_fusion COMMAND test-cuda-moe-fusion)
set_property(TEST cuda_moe_fusion PROPERTY LABELS main)
inferssd_ci_test(test-cuda-moe-fusion cuda_moe_fusion)

if (UNIX)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # The arbiter over the Linux ledger, with cgroup and /proc files injected.
        add_executable(test-ssd-host-arbiter ssd/test-ssd-host-arbiter.cpp ../src/ssd/ple-warmer.cpp)
        target_compile_features(test-ssd-host-arbiter PRIVATE cxx_std_17)
        target_include_directories(test-ssd-host-arbiter PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-host-arbiter PRIVATE ggml-ssd-host Threads::Threads)
        add_test(NAME ssd_host_arbiter COMMAND test-ssd-host-arbiter)
        set_tests_properties(ssd_host_arbiter PROPERTIES LABELS main TIMEOUT 30)
        inferssd_ci_test(test-ssd-host-arbiter ssd_host_arbiter)
    endif()
    add_executable(test-ssd-host-prefault ssd/test-ssd-host-prefault.cpp)
    target_compile_features(test-ssd-host-prefault PRIVATE cxx_std_17)
    target_include_directories(test-ssd-host-prefault PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-host-prefault PRIVATE ggml-base)
    add_test(NAME ssd_host_prefault COMMAND test-ssd-host-prefault)
    set_tests_properties(ssd_host_prefault PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-host-prefault ssd_host_prefault)
endif()

# The arbiter over the native budget sources (macOS, Windows) on this machine.
if (APPLE OR WIN32)
    add_executable(test-ssd-host-budget ssd/test-ssd-host-budget.cpp)
    target_include_directories(test-ssd-host-budget PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-host-budget PRIVATE ggml-ssd-host)
    add_test(NAME ssd_host_budget COMMAND test-ssd-host-budget)
    set_tests_properties(ssd_host_budget PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-host-budget ssd_host_budget)
endif()

# The platform layer runs on every OS: thread placement and arena memory.
add_executable(test-ssd-platform-threads ssd/test-ssd-platform-threads.cpp)
target_include_directories(test-ssd-platform-threads PRIVATE ../ggml/src)
target_link_libraries(test-ssd-platform-threads PRIVATE ggml-ssd-platform)
add_test(NAME ssd_platform_threads COMMAND test-ssd-platform-threads)
# This test measures CPU busy time across the process CPU set.
set_tests_properties(ssd_platform_threads PROPERTIES LABELS main TIMEOUT 60 RUN_SERIAL TRUE)
inferssd_ci_test(test-ssd-platform-threads ssd_platform_threads)
add_executable(test-ssd-platform-memory ssd/test-ssd-platform-memory.cpp)
target_include_directories(test-ssd-platform-memory PRIVATE ../ggml/src)
target_link_libraries(test-ssd-platform-memory PRIVATE ggml-ssd-platform)
if (WIN32)
    target_link_libraries(test-ssd-platform-memory PRIVATE psapi)
endif()
add_test(NAME ssd_platform_memory COMMAND test-ssd-platform-memory)
set_tests_properties(ssd_platform_memory PROPERTIES LABELS main TIMEOUT 30)
inferssd_ci_test(test-ssd-platform-memory ssd_platform_memory)
# Platform files and every read ring this OS builds (Windows: both backends).
add_executable(test-ssd-platform-file ssd/test-ssd-platform-file.cpp)
target_link_libraries(test-ssd-platform-file PRIVATE ggml-ssd-platform)
add_test(NAME ssd_platform_file COMMAND test-ssd-platform-file)
set_tests_properties(ssd_platform_file PROPERTIES LABELS main TIMEOUT 60)
inferssd_ci_test(test-ssd-platform-file ssd_platform_file)
add_executable(test-ssd-read-ring ssd/test-ssd-read-ring.cpp)
target_link_libraries(test-ssd-read-ring PRIVATE ggml-ssd-pool-ring)
foreach(ring_target ggml-ssd-linux-ring ggml-ssd-win-ring)
    if (TARGET ${ring_target})
        target_link_libraries(test-ssd-read-ring PRIVATE ${ring_target})
    endif()
endforeach()
add_test(NAME ssd_read_ring COMMAND test-ssd-read-ring)
set_tests_properties(ssd_read_ring PROPERTIES LABELS main TIMEOUT 120)
inferssd_ci_test(test-ssd-read-ring ssd_read_ring)

add_executable(test-ssd-ple-reader ssd/test-ssd-ple-reader.cpp ../src/ssd/ple-reader.cpp)
target_compile_features(test-ssd-ple-reader PRIVATE cxx_std_17)
target_include_directories(test-ssd-ple-reader PRIVATE ../src ../ggml/src)
target_link_libraries(test-ssd-ple-reader PRIVATE ggml-base ggml-ssd-pool-ring ggml-ssd-platform)
foreach(ring_target ggml-ssd-linux-ring ggml-ssd-win-ring)
    if (TARGET ${ring_target})
        target_link_libraries(test-ssd-ple-reader PRIVATE ${ring_target})
    endif()
endforeach()
add_test(NAME ssd_ple_reader COMMAND test-ssd-ple-reader)
set_tests_properties(ssd_ple_reader PROPERTIES LABELS main TIMEOUT 60)
inferssd_ci_test(test-ssd-ple-reader ssd_ple_reader)

# The expert store's source index on this OS: direct descriptors, identity, lifetime.
if (TARGET ggml-ssd-c0-store)
    add_executable(test-ssd-source-index ssd/test-source-index.cpp)
    target_include_directories(test-ssd-source-index PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-source-index PRIVATE ggml-ssd-c0-store ggml-base)
    add_test(NAME ssd_source_index COMMAND test-ssd-source-index)
    set_tests_properties(ssd_source_index PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-source-index ssd_source_index)
endif()

# A model's facts from its headers, as the engine would load it (llama_ssd_model_facts).
if (LLAMA_SSD_STORE)
    add_executable(test-ssd-model-facts ssd/test-model-facts.cpp)
    target_compile_features(test-ssd-model-facts PRIVATE cxx_std_17)
    target_include_directories(test-ssd-model-facts PRIVATE ../ggml/src ../vendor)
    target_link_libraries(test-ssd-model-facts PRIVATE llama ggml-base)
    add_test(NAME ssd_model_facts COMMAND test-ssd-model-facts ${CMAKE_CURRENT_SOURCE_DIR}/ssd/fixtures/model-facts.json)
    set_tests_properties(ssd_model_facts PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-model-facts ssd_model_facts)
endif()

if (TARGET ggml-cpu)
    add_executable(test-qwen4-spill-rows qwen4exp/test-spill-rows.cpp)
    target_include_directories(test-qwen4-spill-rows PRIVATE ../src ../ggml/src)
    target_link_libraries(test-qwen4-spill-rows PRIVATE ggml-base ggml-cpu)
    add_test(NAME qwen4_spill_rows COMMAND test-qwen4-spill-rows)
    set_tests_properties(qwen4_spill_rows PROPERTIES LABELS unit)
    inferssd_ci_test(test-qwen4-spill-rows qwen4_spill_rows)

    add_executable(test-ssd-split-devices ssd/test-split-devices.cpp)
    target_include_directories(test-ssd-split-devices PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-split-devices PRIVATE llama-common)
    add_test(NAME ssd_split_devices COMMAND test-ssd-split-devices)
    set_tests_properties(ssd_split_devices PROPERTIES LABELS unit)
    inferssd_ci_test(test-ssd-split-devices ssd_split_devices)

    add_executable(test-ssd-prepared-graph ssd/test-ssd-prepared-graph.cpp)
    target_compile_features(test-ssd-prepared-graph PRIVATE cxx_std_17)
    target_include_directories(test-ssd-prepared-graph PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-prepared-graph PRIVATE ggml-base ggml-cpu)
    add_test(NAME ssd_prepared_graph COMMAND test-ssd-prepared-graph)
    set_tests_properties(ssd_prepared_graph PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-prepared-graph ssd_prepared_graph)

    # Not on Windows: they build llama's internal classes, which llama.dll does not export.
    if (UNIX)
        add_executable(test-ssd-runtime-options ssd/test-runtime-options.cpp)
        target_include_directories(test-ssd-runtime-options PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-runtime-options PRIVATE llama ggml-ssd-settings)
        add_test(NAME ssd_runtime_options COMMAND test-ssd-runtime-options)
        set_property(TEST ssd_runtime_options PROPERTY LABELS main)
        inferssd_ci_test(test-ssd-runtime-options ssd_runtime_options)

        add_executable(test-ssd-precompute-memory ssd/test-precompute-memory.cpp)
        target_compile_features(test-ssd-precompute-memory PRIVATE cxx_std_17)
        target_compile_options(test-ssd-precompute-memory PRIVATE -UNDEBUG)
        target_include_directories(test-ssd-precompute-memory PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-precompute-memory PRIVATE llama)
        add_test(NAME ssd_precompute_memory COMMAND test-ssd-precompute-memory)
        inferssd_ci_test(test-ssd-precompute-memory ssd_precompute_memory)

        add_executable(test-ssd-kv-spill ssd/test-kv-spill.cpp)
        target_compile_features(test-ssd-kv-spill PRIVATE cxx_std_17)
        target_include_directories(test-ssd-kv-spill PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-kv-spill PRIVATE llama)
        add_test(NAME ssd_kv_spill COMMAND test-ssd-kv-spill)
        inferssd_ci_test(test-ssd-kv-spill ssd_kv_spill)

        add_executable(test-ssd-kv-dynamic-q8 ssd/test-kv-dynamic-q8.cpp)
        target_compile_features(test-ssd-kv-dynamic-q8 PRIVATE cxx_std_17)
        target_include_directories(test-ssd-kv-dynamic-q8 PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-kv-dynamic-q8 PRIVATE llama)
        add_test(NAME ssd_kv_dynamic_q8 COMMAND test-ssd-kv-dynamic-q8)
        inferssd_ci_test(test-ssd-kv-dynamic-q8 ssd_kv_dynamic_q8)

        add_executable(test-ssd-kv-tensor-limit ssd/test-kv-tensor-limit.cpp)
        target_compile_features(test-ssd-kv-tensor-limit PRIVATE cxx_std_17)
        target_include_directories(test-ssd-kv-tensor-limit PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-kv-tensor-limit PRIVATE llama)
        add_test(NAME ssd_kv_tensor_limit COMMAND test-ssd-kv-tensor-limit)
        inferssd_ci_test(test-ssd-kv-tensor-limit ssd_kv_tensor_limit)

        add_executable(test-ssd-kv-realloc-grow ssd/test-kv-realloc-grow.cpp)
        target_compile_features(test-ssd-kv-realloc-grow PRIVATE cxx_std_17)
        target_include_directories(test-ssd-kv-realloc-grow PRIVATE ../src ../ggml/src)
        target_link_libraries(test-ssd-kv-realloc-grow PRIVATE llama)
        add_test(NAME ssd_kv_realloc_grow COMMAND test-ssd-kv-realloc-grow)
        inferssd_ci_test(test-ssd-kv-realloc-grow ssd_kv_realloc_grow)
    endif()

    add_executable(test-ssd-cpu-growable ssd/test-cpu-growable.cpp)
    target_compile_features(test-ssd-cpu-growable PRIVATE cxx_std_17)
    target_include_directories(test-ssd-cpu-growable PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-cpu-growable PRIVATE ggml ggml-base ggml-cpu)
    if (WIN32)
        target_link_libraries(test-ssd-cpu-growable PRIVATE psapi)
    endif()
    add_test(NAME ssd_cpu_growable COMMAND test-ssd-cpu-growable)
    set_tests_properties(ssd_cpu_growable PROPERTIES LABELS main TIMEOUT 120)
    inferssd_ci_test(test-ssd-cpu-growable ssd_cpu_growable)

    add_executable(test-ssd-spilled-kv-cpu-attn ssd/test-spilled-kv-cpu-attn.cpp)
    target_compile_features(test-ssd-spilled-kv-cpu-attn PRIVATE cxx_std_17)
    target_include_directories(test-ssd-spilled-kv-cpu-attn PRIVATE ../src ../ggml/src)
    target_link_libraries(test-ssd-spilled-kv-cpu-attn PRIVATE ggml ggml-base ggml-cpu)
    add_test(NAME ssd_spilled_kv_cpu_attn COMMAND test-ssd-spilled-kv-cpu-attn)
    inferssd_ci_test(test-ssd-spilled-kv-cpu-attn ssd_spilled_kv_cpu_attn)
    add_executable(test-ssd-settings-telemetry ssd/test-settings-telemetry.cpp)
    target_compile_options(test-ssd-settings-telemetry PRIVATE -UNDEBUG)
    target_include_directories(test-ssd-settings-telemetry PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-settings-telemetry PRIVATE ggml-ssd-settings)
    add_test(NAME ssd_settings_telemetry COMMAND test-ssd-settings-telemetry)
    set_property(TEST ssd_settings_telemetry PROPERTY LABELS main)
    inferssd_ci_test(test-ssd-settings-telemetry ssd_settings_telemetry)

    add_executable(test-ssd-context-telemetry ssd/test-ssd-context-telemetry.cpp)
    target_compile_options(test-ssd-context-telemetry PRIVATE -UNDEBUG)
    target_include_directories(test-ssd-context-telemetry PRIVATE ../src ../ggml/src)
    target_link_libraries(test-ssd-context-telemetry PRIVATE ggml-ssd-settings Threads::Threads)
    add_test(NAME ssd_context_telemetry COMMAND test-ssd-context-telemetry)
    set_tests_properties(ssd_context_telemetry PROPERTIES LABELS main TIMEOUT 30)
    inferssd_ci_test(test-ssd-context-telemetry ssd_context_telemetry)
    add_executable(test-ssd-cpu-api ssd/test-ssd-cpu-api.cpp)
    target_compile_features(test-ssd-cpu-api PRIVATE cxx_std_17)
    target_include_directories(test-ssd-cpu-api PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    target_link_libraries(test-ssd-cpu-api PRIVATE ggml-cpu ggml-base)
    add_test(NAME ssd_cpu_api COMMAND test-ssd-cpu-api)
    set_property(TEST ssd_cpu_api PROPERTY LABELS main)
    inferssd_ci_test(test-ssd-cpu-api ssd_cpu_api)

    add_executable(test-ssd-bf16-dot ssd/test-ssd-bf16-dot.cpp)
    target_compile_features(test-ssd-bf16-dot PRIVATE cxx_std_17)
    target_link_libraries(test-ssd-bf16-dot PRIVATE ggml-cpu ggml-base)
    add_test(NAME ssd_bf16_dot COMMAND test-ssd-bf16-dot)
    set_property(TEST ssd_bf16_dot PROPERTY LABELS unit)
    inferssd_ci_test(test-ssd-bf16-dot ssd_bf16_dot)
endif()

# The RAM cache's lease metadata against real file identities, on every OS.
if (TARGET ggml-ssd-host)
    add_executable(test-ssd-cache-lease ssd/test-ssd-cache-lease.cpp)
    target_compile_features(test-ssd-cache-lease PRIVATE cxx_std_17)
    target_include_directories(test-ssd-cache-lease PRIVATE ../ggml/src)
    target_link_libraries(test-ssd-cache-lease PRIVATE ggml-ssd-host ggml-base Threads::Threads)
    add_test(NAME test-ssd-cache-lease COMMAND test-ssd-cache-lease)
    inferssd_ci_test(test-ssd-cache-lease test-ssd-cache-lease)
endif()

# Linux only: the fixed-route oracle (GNU C) and the CUDA VRAM tier fixtures.
if (TARGET ggml-cpu AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-ssd-cpu-fixed-route ssd/test-cpu-fixed-route.cpp ssd/oracle/routed-math.c)
    target_compile_features(test-ssd-cpu-fixed-route PRIVATE cxx_std_17 c_std_11)
    target_compile_definitions(test-ssd-cpu-fixed-route PRIVATE _GNU_SOURCE)
    target_include_directories(test-ssd-cpu-fixed-route PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    target_link_libraries(test-ssd-cpu-fixed-route PRIVATE ggml-cpu ggml-base Threads::Threads)
    add_test(NAME ssd_cpu_fixed_route COMMAND test-ssd-cpu-fixed-route)
    inferssd_ci_test(test-ssd-cpu-fixed-route ssd_cpu_fixed_route)
    foreach(lease_target test-ssd-vram-ready test-ssd-vram-native test-ssd-vram-pool)
        add_executable(${lease_target} ssd/${lease_target}.cpp)
        target_compile_features(${lease_target} PRIVATE cxx_std_17)
        target_include_directories(${lease_target} PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../ggml/src/ggml-cuda/ssd)
        target_link_libraries(${lease_target} PRIVATE ggml-cpu ggml-base Threads::Threads ${CMAKE_DL_LIBS})
        add_test(NAME ${lease_target} COMMAND ${lease_target})
        inferssd_ci_test(${lease_target} ${lease_target})
    endforeach()
    if (TARGET ssd-vram-tier)
        # GPU tests require explicit ownership of a lane and normally linked
        # backend objects; do not acquire a shared GPU automatically in ctest.
        # They link the backend the tier is built into (CUDA or HIP) and compile in its language.
        get_target_property(tier_language ssd-vram-tier-gpu SSD_GPU_LANGUAGE)
        set(tier_sources ssd/test-ssd-vram-async.cpp ssd/test-ssd-vram-deferred.cpp ssd/test-ssd-vram-backup.cpp
            ssd/test-ssd-vram-format-compat.cpp ssd/test-ssd-vram-pool-cuda.cpp ssd/test-ssd-vram-elastic.cpp
            ssd/test-ssd-vram-reclaim.cpp ssd/test-ssd-vram-mixed.cpp ssd/test-ssd-vram-payload.cpp
            ssd/test-ssd-prefill-scratch.cpp ssd/test-ssd-vram-generic.cpp ssd/test-ssd-vram-mm.cpp
            ssd/test-ssd-vram-group.cpp ssd/test-ssd-cublas-retry.cpp)
        if (tier_language STREQUAL "HIP")
            # CMake keeps a language's rules per directory; ggml-hip enabled HIP in its own, for its architectures
            get_target_property(CMAKE_HIP_ARCHITECTURES ssd-vram-tier-gpu SSD_GPU_ARCHITECTURES)
            enable_language(HIP)
            set_source_files_properties(${tier_sources} PROPERTIES LANGUAGE HIP)
        endif()
        foreach(tier_test test-ssd-vram-async test-ssd-vram-deferred test-ssd-vram-backup
                test-ssd-vram-format-compat test-ssd-vram-pool-cuda
                test-ssd-vram-elastic test-ssd-vram-reclaim test-ssd-vram-mixed test-ssd-vram-payload)
            add_executable(${tier_test} ssd/${tier_test}.cpp)
            target_compile_features(${tier_test} PRIVATE cxx_std_17)
            target_compile_options(${tier_test} PRIVATE -fno-fast-math -ffp-contract=off)
            target_include_directories(${tier_test} PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../ggml/src/ggml-cuda/ssd ../vendor)
            target_link_libraries(${tier_test} PRIVATE ggml-ssd-host ggml-cpu ggml-base ssd-vram-tier-gpu Threads::Threads ${CMAKE_DL_LIBS})
            add_dependencies(${tier_test} ssd-vram-tier)
        endforeach()
        add_executable(test-ssd-prefill-scratch ssd/test-ssd-prefill-scratch.cpp)
        target_compile_features(test-ssd-prefill-scratch PRIVATE cxx_std_17)
        target_compile_options(test-ssd-prefill-scratch PRIVATE -fno-fast-math -ffp-contract=off)
        target_include_directories(test-ssd-prefill-scratch PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../vendor)
        target_link_libraries(test-ssd-prefill-scratch PRIVATE ggml-ssd-host ggml-cpu ggml-base ssd-vram-tier-gpu Threads::Threads ${CMAKE_DL_LIBS})
        add_dependencies(test-ssd-prefill-scratch ssd-vram-tier)
        add_executable(test-ssd-vram-generic ssd/test-ssd-vram-generic.cpp)
        target_compile_features(test-ssd-vram-generic PRIVATE cxx_std_17)
        target_include_directories(test-ssd-vram-generic PRIVATE ../ggml/src ../ggml/src/ggml-cpu
            ../ggml/src/ggml-cuda/ssd ../vendor)
        target_link_libraries(test-ssd-vram-generic PRIVATE ggml-ssd-host ggml-cpu ggml-base ssd-vram-tier-gpu
            Threads::Threads ${CMAKE_DL_LIBS})
        add_dependencies(test-ssd-vram-generic ssd-vram-tier)
        # The GPU backend's grouped-expert products against ggml's CPU MUL_MAT (owned GPU; not in ctest).
        add_executable(test-ssd-vram-mm ssd/test-ssd-vram-mm.cpp)
        target_compile_features(test-ssd-vram-mm PRIVATE cxx_std_17)
        target_include_directories(test-ssd-vram-mm PRIVATE ../ggml/src/ggml-cuda/ssd)
        target_link_libraries(test-ssd-vram-mm PRIVATE ggml-cpu ggml-base ssd-vram-tier-gpu)
        # The tier's grouped prefill engine against the CPU lane, and its timing mode (owned GPU; not in ctest).
        add_executable(test-ssd-vram-group ssd/test-ssd-vram-group.cpp)
        target_compile_features(test-ssd-vram-group PRIVATE cxx_std_17)
        target_include_directories(test-ssd-vram-group PRIVATE ../ggml/src ../ggml/src/ggml-cpu
            ../ggml/src/ggml-cuda/ssd ../vendor)
        target_link_libraries(test-ssd-vram-group PRIVATE ggml-ssd-host ggml-cpu ggml-base ssd-vram-tier-gpu Threads::Threads ${CMAKE_DL_LIBS})
        add_dependencies(test-ssd-vram-group ssd-vram-tier)
        # Linux shared-library interposition keeps the cuBLAS failure fixture local to this executable.
        # Like the other CUDA fixtures, run explicitly on an owned GPU, not in hosted CPU ctest.
        if (BUILD_SHARED_LIBS)
            add_executable(test-ssd-cublas-retry ssd/test-ssd-cublas-retry.cpp)
            target_compile_features(test-ssd-cublas-retry PRIVATE cxx_std_17)
            target_include_directories(test-ssd-cublas-retry PRIVATE ../ggml/include ../ggml/src)
            # hipBLAS comes with the HIP backend; cuBLAS is linked for its declarations' library
            target_link_libraries(test-ssd-cublas-retry PRIVATE ssd-vram-tier-gpu)
            if (NOT tier_language STREQUAL "HIP")
                target_link_libraries(test-ssd-cublas-retry PRIVATE CUDA::cublas)
                add_executable(test-cuda-memory-probe ssd/test-cuda-memory-probe.cpp)
                target_link_libraries(test-cuda-memory-probe PRIVATE ssd-vram-tier-gpu ggml-base CUDA::cudart ${CMAKE_DL_LIBS})
                add_executable(test-ssd-cublas-reserve ssd/test-ssd-cublas-reserve.cpp)
                target_compile_features(test-ssd-cublas-reserve PRIVATE cxx_std_17)
                target_include_directories(test-ssd-cublas-reserve PRIVATE ../ggml/src)
                target_link_libraries(test-ssd-cublas-reserve PRIVATE ssd-vram-tier-gpu ggml-base CUDA::cublas ${CMAKE_DL_LIBS})
            endif()
        endif()
        # The error fixture explicitly injects callbacks around the real linked component.
        target_link_libraries(test-ssd-vram-elastic PRIVATE ssd-vram-tier-gpu)
        target_link_libraries(test-ssd-vram-reclaim PRIVATE ssd-vram-tier-gpu)
    endif()
    if (TARGET ssd-vram-tier AND LLAMA_SSD_STORE)
        add_executable(test-ssd-dense-stream ssd/test-dense-stream.cpp)
        target_compile_features(test-ssd-dense-stream PRIVATE cxx_std_17)
        target_include_directories(test-ssd-dense-stream PRIVATE ../src ../include ../ggml/src)
        target_link_libraries(test-ssd-dense-stream PRIVATE llama ssd-vram-tier-gpu ggml-cpu ggml-ssd)
        add_test(NAME ssd_dense_stream COMMAND test-ssd-dense-stream)
        set_tests_properties(ssd_dense_stream PROPERTIES LABELS main TIMEOUT 120)
    endif()
endif()

# The SSD executor on every OS: the CPU sink, grouped prefill, RAM cache and next-layer prefetch,
# bit for bit against ggml CPU reference graphs. Fixture files sit in the OS temporary directory.
# Cases that need a Linux facility (cgroup v2 limits, /proc, fork with RLIMIT_MEMLOCK, pread
# interposition) skip those parts elsewhere; the executables say which.
if (TARGET ggml-cpu)
    add_executable(test-test-resources ssd/test-test-resources.cpp)
    target_link_libraries(test-test-resources PRIVATE ggml-ssd-host)
    add_test(NAME test_resources COMMAND test-test-resources)
    set_tests_properties(test_resources PROPERTIES LABELS unit SKIP_RETURN_CODE 77)
    inferssd_ci_test(test-test-resources test_resources)
    add_executable(test-ssd-cpu-sink ssd/test-ssd-cpu-sink.cpp)
    target_include_directories(test-ssd-cpu-sink PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../vendor)
    target_link_libraries(test-ssd-cpu-sink PRIVATE ggml-ssd-host ggml-ssd-settings ggml-cpu ggml-base Threads::Threads)
    add_test(NAME ssd_cpu_sink COMMAND test-ssd-cpu-sink)
    add_test(NAME dsv41_q2_cpu_sink_decode COMMAND test-ssd-cpu-sink
        --q2-activation-test --threads 9 --ring-experts 8)

    add_test(NAME dsv41_mixed_iq_cpu_sink_decode COMMAND test-ssd-cpu-sink
        --dsv41-iq-test --threads 9 --ring-experts 8)
    set_tests_properties(dsv41_mixed_iq_cpu_sink_decode PROPERTIES LABELS device SKIP_RETURN_CODE 77)

    add_test(NAME ssd_cpu_sink_schedule_invalid COMMAND test-ssd-cpu-sink --schedule-invalid)
    # Sink nodes in ggml graphs on a ggml threadpool of 1, 2, 3 and all CPUs: the production schedule, and a
    # polling one.
    add_test(NAME ssd_cpu_sink_threadpool COMMAND test-ssd-cpu-sink --threadpool-tests --ring-experts 8
        --fixture ready_first=1 --fixture early_up_gate=1 --fixture role_major=1
        --fixture nonblocking_down_sched=1 --fixture dynamic_rows=1 --fixture dynamic_chunk_rows=64)
    add_test(NAME ssd_cpu_sink_threadpool_poll COMMAND test-ssd-cpu-sink --threadpool-tests --ring-experts 1
        --fixture poll_us=100)
    set_tests_properties(ssd_cpu_sink_threadpool ssd_cpu_sink_threadpool_poll PROPERTIES TIMEOUT 180)
    # SwiGLU experts (qwen4exp's geometry; a BF16 shape with a scalar tail) in decode and grouped prefill on a
    # ggml threadpool, against build_moe_ffn's graph with ggml_swiglu_split: the production schedule and the
    # ordinary one.
    set(swiglu_ready_args --ring-experts 8
        --fixture ready_first=1 --fixture early_up_gate=1 --fixture role_major=1
        --fixture nonblocking_down_sched=1 --fixture dynamic_rows=1 --fixture dynamic_chunk_rows=64)
    set(swiglu_ordinary_args --ring-experts 1 --fixture ready_first=0)
    add_test(NAME ssd_cpu_sink_swiglu COMMAND test-ssd-cpu-sink --swiglu-tests --swiglu-graph-only ${swiglu_ready_args})
    add_test(NAME ssd_cpu_sink_swiglu_ordinary COMMAND test-ssd-cpu-sink --swiglu-tests --swiglu-graph-only ${swiglu_ordinary_args})
    # Keep the mixed IQ3_XXS/Q2_0 fixture in separate processes so each SwiGLU suite fits the hosted timeout.
    add_test(NAME ssd_cpu_sink_swiglu_q2 COMMAND test-ssd-cpu-sink --swiglu-q2-tests --swiglu-graph-only ${swiglu_ready_args})
    add_test(NAME ssd_cpu_sink_swiglu_q2_ordinary COMMAND test-ssd-cpu-sink --swiglu-q2-tests --swiglu-graph-only ${swiglu_ordinary_args})
    set_tests_properties(ssd_cpu_sink_swiglu ssd_cpu_sink_swiglu_ordinary
        ssd_cpu_sink_swiglu_q2 ssd_cpu_sink_swiglu_q2_ordinary PROPERTIES TIMEOUT 300)
    # Keep each model's large workspace check independently schedulable under both schedules.
    foreach(swiglu_shape q8_0_model iq1_s_iq4_nl_model iq3_xxs_q2_0_model)
        set(swiglu_suite --swiglu-tests)
        if (swiglu_shape STREQUAL "iq3_xxs_q2_0_model")
            set(swiglu_suite --swiglu-q2-tests)
        endif()
        foreach(swiglu_schedule ready ordinary)
            set(swiglu_test ssd_cpu_sink_swiglu_workspace_${swiglu_shape}_${swiglu_schedule})
            add_test(NAME ${swiglu_test} COMMAND test-ssd-cpu-sink ${swiglu_suite}
                --swiglu-workspace-shape ${swiglu_shape} ${swiglu_${swiglu_schedule}_args})
            set_tests_properties(${swiglu_test} PROPERTIES TIMEOUT 300)
        endforeach()
    endforeach()
    # The grouped prefill's cross-layer read-ahead: layer 2's experts read into the pool during layer 1's call, used
    # bit for bit as reads; injected read failures; a decode run between layers; destruction while it reads. The
    # production schedule with several participants, and one participant with one expert in flight.
    add_test(NAME ssd_cpu_sink_lookahead COMMAND test-ssd-cpu-sink --lookahead-tests --threads 4 --ring-experts 8
        --fixture ready_first=1 --fixture early_up_gate=1 --fixture role_major=1
        --fixture nonblocking_down_sched=1 --fixture dynamic_rows=1 --fixture dynamic_chunk_rows=64)
    add_test(NAME ssd_cpu_sink_lookahead_d1 COMMAND test-ssd-cpu-sink --lookahead-tests --threads 2 --ring-experts 1
        --fixture ready_first=0)
    set_tests_properties(ssd_cpu_sink_lookahead ssd_cpu_sink_lookahead_d1 PROPERTIES TIMEOUT 180)
    # A decode step of several rows (a token and the draft rows it verifies) as one run, against each row's own run:
    # bit for bit, its experts read once, and the RAM cache as the rows' own runs leave it. Several participants, and
    # one participant with one expert in flight.
    add_test(NAME ssd_cpu_sink_rows COMMAND test-ssd-cpu-sink --rows-tests --threads 4 --ring-experts 8
        --fixture read_fixed=0 --fixture profile=0)
    add_test(NAME ssd_cpu_sink_rows_d1 COMMAND test-ssd-cpu-sink --rows-tests --threads 2 --ring-experts 1
        --fixture read_fixed=1 --fixture profile=0)
    set_tests_properties(ssd_cpu_sink_rows ssd_cpu_sink_rows_d1 PROPERTIES TIMEOUT 180)
    # Muse Spark's experts with their post norm (Q8_0; BF16, also from native payload ranges and the RAM cache) in
    # decode and grouped prefill, against the MoE graph Muse builds, bit for bit.
    add_test(NAME ssd_cpu_sink_muse_q8_0 COMMAND test-ssd-cpu-sink --muse-q8-test --threads 2)
    add_test(NAME ssd_cpu_sink_muse_bf16 COMMAND test-ssd-cpu-sink --muse-bf16-test --threads 2)
    set_tests_properties(ssd_cpu_sink_muse_q8_0 ssd_cpu_sink_muse_bf16 PROPERTIES TIMEOUT 180)
    # A decode microbenchmark, not a CTest: test-ssd-sink-bench --help.
    add_executable(test-ssd-sink-bench ssd/test-ssd-sink-bench.cpp)
    target_include_directories(test-ssd-sink-bench PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    target_link_libraries(test-ssd-sink-bench PRIVATE ggml-ssd-host ggml-cpu ggml-base Threads::Threads)
    # Trait-selected kernels (MXFP4/Q8_0, Q8_0 down, Q3_K) and the SiTU and
    # SWIGLU_CLAMP activations against a MUL_MAT_ID graph; the RAM cache cases
    # require a finite cgroup memory limit like the other cache tests.
    foreach(activation_threads 2 16)
        foreach(activation_depth 1 8)
            foreach(activation_ready 0 1)
                set(activation_test ssd_cpu_sink_activation_t${activation_threads}_d${activation_depth}_ready${activation_ready})
                add_test(NAME ${activation_test} COMMAND test-ssd-cpu-sink --activation-tests
                    --threads ${activation_threads} --ring-experts ${activation_depth}
                    --fixture ready_first=${activation_ready} --fixture read_fixed=${activation_ready} --fixture profile=0)
                set_tests_properties(${activation_test} PROPERTIES TIMEOUT 180)
            endforeach()
        endforeach()
    endforeach()
    foreach(early_threads 2 16)
        foreach(early_depth 1 8)
            foreach(early_ready 0 1)
                set(early_test ssd_cpu_sink_early_t${early_threads}_d${early_depth}_ready${early_ready})
                add_test(NAME ${early_test} COMMAND test-ssd-cpu-sink --early-up-gate-tests
                    --threads ${early_threads} --ring-experts ${early_depth}
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture ready_first=${early_ready} --fixture read_fixed=${early_ready} --fixture profile=0)
                set_tests_properties(${early_test} PROPERTIES TIMEOUT 180)
                set(poll_test ssd_cpu_sink_poll_t${early_threads}_d${early_depth}_ready${early_ready})
                add_test(NAME ${poll_test} COMMAND test-ssd-cpu-sink --poll-tests
                    --threads ${early_threads} --ring-experts ${early_depth}
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture ready_first=${early_ready} --fixture read_fixed=${early_ready} --fixture profile=0)
                set_tests_properties(${poll_test} PROPERTIES TIMEOUT 180)
            endforeach()
        endforeach()
    endforeach()
    foreach(role_threads 2 16)
        foreach(role_depth 1 8)
            foreach(role_ready 0 1)
                set(role_test ssd_cpu_sink_role_major_t${role_threads}_d${role_depth}_ready${role_ready})
                add_test(NAME ${role_test} COMMAND test-ssd-cpu-sink --role-major-tests
                    --threads ${role_threads} --ring-experts ${role_depth}
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture ready_first=${role_ready} --fixture read_fixed=${role_ready} --fixture profile=0)
                set_tests_properties(${role_test} PROPERTIES TIMEOUT 180)
            endforeach()
        endforeach()
    endforeach()
    foreach(nonblocking_threads 2 16)
        foreach(nonblocking_depth 1 8)
            foreach(nonblocking_fixed 0 1)
                set(nonblocking_test ssd_cpu_sink_nonblocking_down_t${nonblocking_threads}_d${nonblocking_depth}_fixed${nonblocking_fixed})
                add_test(NAME ${nonblocking_test} COMMAND test-ssd-cpu-sink --nonblocking-down-tests
                    --threads ${nonblocking_threads} --ring-experts ${nonblocking_depth}
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture ready_first=1 --fixture read_fixed=${nonblocking_fixed} --fixture profile=0)
                set_tests_properties(${nonblocking_test} PROPERTIES TIMEOUT 180)
            endforeach()
        endforeach()
    endforeach()
    add_test(NAME ssd_cpu_sink_early_cache COMMAND test-ssd-cpu-sink --cache-tests --threads 16 --ring-experts 8
                    --fixture early_up_gate=1 --fixture ready_first=1 --fixture read_fixed=1)
    set_tests_properties(ssd_cpu_sink_early_cache PROPERTIES TIMEOUT 180)
    add_test(NAME ssd_cpu_sink_poll_early COMMAND test-ssd-cpu-sink --poll-early-tests --threads 16 --ring-experts 8
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture ready_first=1 --fixture read_fixed=0 --fixture profile=0)
    set_tests_properties(ssd_cpu_sink_poll_early PROPERTIES TIMEOUT 180)
    foreach(schedule_threads 2 12 16)
        foreach(schedule_depth 1 8)
            set(schedule_test ssd_cpu_sink_ordinary_schedule_t${schedule_threads}_d${schedule_depth})
            add_test(NAME ${schedule_test} COMMAND test-ssd-cpu-sink --schedule-tests
                --threads ${schedule_threads} --ring-experts ${schedule_depth}
                    --fixture cache_policy=lru --fixture cache_allocation=uniform --fixture read_fixed=0 --fixture profile=0)
            set_tests_properties(${schedule_test} PROPERTIES TIMEOUT 180)
        endforeach()
    endforeach()
    add_test(NAME ssd_cpu_sink_trace_profile COMMAND test-ssd-cpu-sink --trace-profile --threads 4 --ring-experts 1
                    --fixture read_fixed=0)
    set_tests_properties(ssd_cpu_sink_trace_profile PROPERTIES TIMEOUT 180)
    # the RAM cache cases require a finite cgroup memory limit like the other cache tests
    add_test(NAME ssd_cpu_sink_prefetch COMMAND test-ssd-cpu-sink --prefetch-tests --threads 4 --ring-experts 2
                    --fixture read_fixed=0 --fixture profile=0)
    set_tests_properties(ssd_cpu_sink_prefetch PROPERTIES TIMEOUT 180)
    # the RAM cache's storage at load (a finite cgroup memory limit, like the other cache cases)
    add_test(NAME ssd_cpu_sink_cache_load COMMAND test-ssd-cpu-sink --cache-load-tests --threads 4 --ring-experts 2
                    --fixture read_fixed=0 --fixture profile=0)
    set_tests_properties(ssd_cpu_sink_cache_load PROPERTIES TIMEOUT 180)
    # an allocation outside the caches, the CPU backend's work buffer, takes room from a RAM cache that took the
    # envelope at load (a finite memory envelope, like the other cache cases)
    add_test(NAME ssd_cpu_sink_work_reclaim COMMAND test-ssd-cpu-sink --work-reclaim-tests --threads 2 --ring-experts 2
                    --fixture read_fixed=0 --fixture profile=0)
    set_tests_properties(ssd_cpu_sink_work_reclaim PROPERTIES TIMEOUT 180)
    # the prefetch against the GPU tier's residency, with a stand-in tier the executable exports (no GPU)
    add_executable(test-ssd-prefetch-tier ssd/test-ssd-prefetch-tier.cpp)
    target_include_directories(test-ssd-prefetch-tier PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../vendor)
    target_link_libraries(test-ssd-prefetch-tier PRIVATE ggml-ssd-host ggml-ssd-settings ggml-cpu ggml-base Threads::Threads)
    add_test(NAME ssd_prefetch_tier COMMAND test-ssd-prefetch-tier)
    set_tests_properties(ssd_prefetch_tier PROPERTIES TIMEOUT 180)
    # a decode step's rows as one run against a stand-in GPU tier that serves fixed experts (no GPU)
    add_executable(test-ssd-rows-tier ssd/test-ssd-rows-tier.cpp)
    target_include_directories(test-ssd-rows-tier PRIVATE ../ggml/src ../ggml/src/ggml-cpu ../vendor)
    target_link_libraries(test-ssd-rows-tier PRIVATE ggml-ssd-host ggml-ssd-settings ggml-cpu ggml-base Threads::Threads)
    add_test(NAME ssd_cpu_sink_rows_tier COMMAND test-ssd-rows-tier --threads 4 --ring-experts 2)
    set_tests_properties(ssd_cpu_sink_rows_tier PROPERTIES TIMEOUT 180)
    add_test(NAME ssd_cpu_sink_registered COMMAND test-ssd-cpu-sink --registered-lifecycle
                    --fixture read_fixed=1)

    # A single compute participant and ring=1, and several participants with ring wraparound.
    foreach(cache_threads 2 4)
        math(EXPR cache_depth "${cache_threads} / 2")
        foreach(cache_fixed RANGE 0 1)
            set(cache_test ssd_cpu_sink_cache_t${cache_threads}_fixed${cache_fixed})
            add_test(NAME ${cache_test} COMMAND test-ssd-cpu-sink --cache-tests
                --threads ${cache_threads} --ring-experts ${cache_depth}
                    --fixture read_fixed=${cache_fixed} --fixture profile=0)
            set_tests_properties(${cache_test} PROPERTIES TIMEOUT 180)
        endforeach()
    endforeach()
    foreach(cache_threads 4 16)
        foreach(cache_depth 1 8)
            set(max_cache_test ssd_cpu_sink_max_cache_t${cache_threads}_d${cache_depth})
            add_test(NAME ${max_cache_test} COMMAND test-ssd-cpu-sink --max-cache-tests
                --threads ${cache_threads} --ring-experts ${cache_depth}
                    --fixture cache_allocation=uniform --fixture ready_first=1 --fixture read_fixed=0 --fixture profile=0)
            set_tests_properties(${max_cache_test} PROPERTIES TIMEOUT 180)
        endforeach()
    endforeach()
    foreach(cache_policy lru lfu decay count_decay2)
        foreach(cache_allocation priority uniform global)
            set(large_test ssd_cpu_sink_large_${cache_policy}_${cache_allocation})
            add_test(NAME ${large_test} COMMAND test-ssd-cpu-sink --cache-large-tests --threads 4 --ring-experts 1
                    --fixture cache_policy=${cache_policy} --fixture cache_allocation=${cache_allocation} --fixture read_fixed=1 --fixture profile=0)
            set_tests_properties(${large_test} PROPERTIES TIMEOUT 180)
            foreach(cache_transport RANGE 0 1)
                set(policy_test ssd_cpu_sink_policy_${cache_policy}_${cache_allocation}_fixed${cache_transport})
                add_test(NAME ${policy_test} COMMAND test-ssd-cpu-sink --cache-policy-tests --threads 4 --ring-experts 2
                    --fixture cache_policy=${cache_policy} --fixture cache_allocation=${cache_allocation} --fixture read_fixed=${cache_transport} --fixture profile=0)
                set_tests_properties(${policy_test} PROPERTIES TIMEOUT 180)
            endforeach()
        endforeach()
    endforeach()
    # Not on Windows: it builds llama's internal graph classes, which llama.dll does not export.
    if (NOT WIN32)
        add_executable(test-ssd-cpu-prefill-graph ssd/test-ssd-cpu-prefill-graph.cpp)
        target_compile_features(test-ssd-cpu-prefill-graph PRIVATE cxx_std_17)
        target_include_directories(test-ssd-cpu-prefill-graph PRIVATE ../src ../ggml/src ../ggml/src/ggml-cpu)
        target_link_libraries(test-ssd-cpu-prefill-graph PRIVATE llama ggml-cpu)
        add_test(NAME ssd_cpu_prefill_graph COMMAND test-ssd-cpu-prefill-graph)
    endif()
    add_executable(test-ssd-cpu-prefill ssd/test-ssd-cpu-prefill.cpp)
    target_include_directories(test-ssd-cpu-prefill PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
    target_link_libraries(test-ssd-cpu-prefill PRIVATE ggml-ssd-host ggml-cpu ggml-base Threads::Threads)
    add_test(NAME ssd_cpu_prefill COMMAND test-ssd-cpu-prefill)
    # A manual x86 kernel benchmark; not on Windows, where ggml-cpu.dll does not export the kernels it calls.
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT WIN32)
        add_executable(test-ssd-mxfp4-gemm ssd/test-ssd-mxfp4-gemm.cpp)
        target_include_directories(test-ssd-mxfp4-gemm PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
        target_link_libraries(test-ssd-mxfp4-gemm PRIVATE ggml-cpu ggml-base)
    endif()
    foreach(retain_depth 1 8)
        add_test(NAME ssd_cpu_prefill_retain_d${retain_depth} COMMAND test-ssd-cpu-prefill
            --cache-retention --threads 4 --ring-experts ${retain_depth}
                    --fixture read_fixed=0 --fixture ready_first=1 --fixture cache_allocation=uniform)
        set_tests_properties(ssd_cpu_prefill_retain_d${retain_depth} PROPERTIES TIMEOUT 180)
    endforeach()
    add_test(NAME ssd_cpu_prefill_registered COMMAND test-ssd-cpu-prefill --threads 4 --ring-experts 2
                    --fixture read_fixed=1)

    foreach(lifecycle_threads 2 4)
        math(EXPR lifecycle_depth "${lifecycle_threads} / 2")
        foreach(lifecycle_fixed RANGE 0 1)
            set(lifecycle_test ssd_cpu_prefill_cache_t${lifecycle_threads}_fixed${lifecycle_fixed})
            add_test(NAME ${lifecycle_test} COMMAND test-ssd-cpu-prefill --cache-lifecycle
                --threads ${lifecycle_threads} --ring-experts ${lifecycle_depth}
                    --fixture read_fixed=${lifecycle_fixed} --fixture profile=0)
            set_tests_properties(${lifecycle_test} PROPERTIES TIMEOUT 180)
        endforeach()
    endforeach()
endif()

add_executable(test-moe-common-cross-role ssd/test-moe-common-cross-role.cpp)
add_test(NAME moe_common_cross_role COMMAND test-moe-common-cross-role)
set_property(TEST moe_common_cross_role PROPERTY LABELS main)
inferssd_ci_test(test-moe-common-cross-role moe_common_cross_role)

# Device allocations admitted against the reserve and the free memory; on unified memory it measures the Linux host
# budget (budget-linux.h, /proc/sys/vm, sysconf).
if (TARGET ssd-vram-tier-gpu OR GGML_CUDA)
    add_executable(test-cuda-memory-reserve ssd/test-cuda-memory-reserve.cpp)
    if (TARGET ssd-vram-tier-gpu)
        # the backend the tier is built into, CUDA or HIP, in its language
        get_target_property(reserve_language ssd-vram-tier-gpu SSD_GPU_LANGUAGE)
        if (reserve_language STREQUAL "HIP")
            get_target_property(CMAKE_HIP_ARCHITECTURES ssd-vram-tier-gpu SSD_GPU_ARCHITECTURES)
            enable_language(HIP)
            set_source_files_properties(ssd/test-cuda-memory-reserve.cpp PROPERTIES LANGUAGE HIP)
        endif()
        target_link_libraries(test-cuda-memory-reserve PRIVATE ggml ssd-vram-tier-gpu)
    else()
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(test-cuda-memory-reserve PRIVATE ggml ggml-cuda CUDA::cudart)
    endif()
    target_include_directories(test-cuda-memory-reserve PRIVATE ../ggml/src)
    add_test(NAME cuda_memory_reserve COMMAND test-cuda-memory-reserve)
    set_tests_properties(cuda_memory_reserve PROPERTIES LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
endif()

if (GGML_CUDA AND GGML_CUDA_GRAPHS)
    find_package(CUDAToolkit REQUIRED)
    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 11.4)
        add_executable(test-cuda-graph-gemm ssd/test-cuda-graph-gemm.cpp)
        target_link_libraries(test-cuda-graph-gemm PRIVATE ggml ggml-cuda CUDA::cudart)
        add_test(NAME cuda_graph_gemm COMMAND test-cuda-graph-gemm)
        set_tests_properties(cuda_graph_gemm PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
    endif()
endif()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4           ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER AND NOT EMSCRIPTEN)
    llama_build(ssd/test-server-prompt-cache-restart.cpp)
    target_include_directories(test-server-prompt-cache-restart PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-server-prompt-cache-restart PRIVATE server-context)
    llama_test(test-server-prompt-cache-restart)
    set_tests_properties(test-server-prompt-cache-restart PROPERTIES TIMEOUT 60)
    inferssd_ci_test(test-server-prompt-cache-restart test-server-prompt-cache-restart)
    llama_build(ssd/test-server-draft-probs.cpp)
    target_include_directories(test-server-draft-probs PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-draft-probs PRIVATE server-context)
    llama_test(test-server-draft-probs)
    set_tests_properties(test-server-draft-probs PROPERTIES TIMEOUT 60)
    inferssd_ci_test(test-server-draft-probs test-server-draft-probs)

    llama_build_and_test(ssd/test-server-hosted-history.cpp)
    target_include_directories(test-server-hosted-history PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-hosted-history PRIVATE server-context)
    set_tests_properties(test-server-hosted-history PROPERTIES TIMEOUT 10)
    inferssd_ci_test(test-server-hosted-history test-server-hosted-history)

    llama_build_and_test(ssd/test-server-prompt-cache-cancel.cpp)
    target_include_directories(test-server-prompt-cache-cancel PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache-cancel PRIVATE server-context)
    set_tests_properties(test-server-prompt-cache-cancel PROPERTIES TIMEOUT 60)
    inferssd_ci_test(test-server-prompt-cache-cancel test-server-prompt-cache-cancel)

    llama_build_and_test(ssd/test-server-image-gen.cpp)
    target_include_directories(test-server-image-gen PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-image-gen PRIVATE server-context cpp-httplib)
    set_tests_properties(test-server-image-gen PROPERTIES TIMEOUT 30)
    inferssd_ci_test(test-server-image-gen test-server-image-gen)

    llama_build_and_test(ssd/test-server-response-reader.cpp)
    target_include_directories(test-server-response-reader PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-response-reader PRIVATE server-context)
    set_tests_properties(test-server-response-reader PROPERTIES TIMEOUT 10)
    inferssd_ci_test(test-server-response-reader test-server-response-reader)

    llama_build_and_test(ssd/test-server-anthropic-safeguards.cpp)
    target_include_directories(test-server-anthropic-safeguards PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-anthropic-safeguards PRIVATE server-context)
    set_tests_properties(test-server-anthropic-safeguards PROPERTIES TIMEOUT 10)
    inferssd_ci_test(test-server-anthropic-safeguards test-server-anthropic-safeguards)

    llama_build_and_test(ssd/test-server-anthropic-stream.cpp ../tools/server/server-http.cpp)
    target_include_directories(test-server-anthropic-stream PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-anthropic-stream PRIVATE server-context cpp-httplib)
    set_tests_properties(test-server-anthropic-stream PROPERTIES TIMEOUT 30)
    inferssd_ci_test(test-server-anthropic-stream test-server-anthropic-stream)
endif()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-sampling.cpp)
    llama_build_and_test(test-reasoning-budget.cpp)
    inferssd_ci_test(test-reasoning-budget test-reasoning-budget)
    llama_build_and_test(test-grammar-parser.cpp)
    llama_build_and_test(test-grammar-integration.cpp)
    llama_build_and_test(test-llama-grammar.cpp)
    llama_build_and_test(test-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build(ssd/test-server-tooluse-delivery.cpp)
    target_include_directories(test-server-tooluse-delivery PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-tooluse-delivery PRIVATE server-context)
    llama_build(ssd/test-server-output-parser-delivery.cpp)
    target_include_directories(test-server-output-parser-delivery PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-output-parser-delivery PRIVATE server-context)
    llama_build(ssd/test-server-chat-output-source.cpp)
    target_include_directories(test-server-chat-output-source PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-chat-output-source PRIVATE server-context)
    llama_build(ssd/test-server-chat-literal.cpp)
    target_include_directories(test-server-chat-literal PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-chat-literal PRIVATE server-context)
    llama_build_and_test(ssd/test-server-control-token-delivery.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    target_include_directories(test-server-control-token-delivery PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-server-control-token-delivery PRIVATE server-context)
    inferssd_ci_test(test-server-control-token-delivery test-server-control-token-delivery)
    llama_build_and_test(ssd/test-server-prompt-cache.cpp)
    target_include_directories(test-server-prompt-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache PRIVATE server-context)
    inferssd_ci_test(test-server-prompt-cache test-server-prompt-cache)
    llama_build_and_test(ssd/test-server-identifiers.cpp)
    target_include_directories(test-server-identifiers PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-identifiers PRIVATE server-context)
    inferssd_ci_test(test-server-identifiers test-server-identifiers)
    llama_build_and_test(ssd/test-server-app-versions.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-server-app-versions PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-app-versions PRIVATE server-context)
    inferssd_ci_test(test-server-app-versions test-server-app-versions)
    llama_build_and_test(ssd/test-server-prompt-cache-conversation.cpp)
    target_include_directories(test-server-prompt-cache-conversation PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prompt-cache-conversation PRIVATE server-context)
    inferssd_ci_test(test-server-prompt-cache-conversation test-server-prompt-cache-conversation)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET ggml-cpu)
        # Requires an explicit tiny GGUF/alias and the admitted 8GiB/noSwap scope;
        # deliberately not an asset-free CTest entry.
        add_executable(test-server-prompt-cache-native ssd/test-server-prompt-cache-native.cpp)
        target_include_directories(test-server-prompt-cache-native PRIVATE ../src ../tools/server ../ggml/src)
        target_link_libraries(test-server-prompt-cache-native PRIVATE server-context ggml-cpu)
        target_compile_features(test-server-prompt-cache-native PRIVATE cxx_std_17)
    endif()
    llama_build_and_test(ssd/test-server-text-reuse.cpp)
    target_include_directories(test-server-text-reuse PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-text-reuse PRIVATE server-context)
    inferssd_ci_test(test-server-text-reuse test-server-text-reuse)
    llama_build_and_test(ssd/test-server-runtime-routing.cpp)
    target_include_directories(test-server-runtime-routing PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-runtime-routing PRIVATE server-context)
    inferssd_ci_test(test-server-runtime-routing test-server-runtime-routing)
    llama_build_and_test(ssd/test-server-reasoning-effort.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-server-reasoning-effort PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-reasoning-effort PRIVATE server-context)
    inferssd_ci_test(test-server-reasoning-effort test-server-reasoning-effort)
    llama_build_and_test(ssd/test-server-responses-custom-tools.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    target_include_directories(test-server-responses-custom-tools PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-responses-custom-tools PRIVATE server-context)
    inferssd_ci_test(test-server-responses-custom-tools test-server-responses-custom-tools)
    llama_build_and_test(ssd/test-server-context-tools.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-server-context-tools PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-context-tools PRIVATE server-context)
    inferssd_ci_test(test-server-context-tools test-server-context-tools)
    llama_build_and_test(ssd/test-server-code-mode.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    target_include_directories(test-server-code-mode PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-code-mode PRIVATE server-context)
    inferssd_ci_test(test-server-code-mode test-server-code-mode)
    llama_build_and_test(ssd/test-server-responses-text-format.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-server-responses-text-format PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-responses-text-format PRIVATE server-context)
    inferssd_ci_test(test-server-responses-text-format test-server-responses-text-format)
    llama_build_and_test(ssd/test-server-adaptive-prefill.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    target_include_directories(test-server-adaptive-prefill PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-adaptive-prefill PRIVATE server-context)
    inferssd_ci_test(test-server-adaptive-prefill test-server-adaptive-prefill)
    llama_build_and_test(ssd/test-server-fast-title.cpp)
    target_include_directories(test-server-fast-title PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-fast-title PRIVATE server-context)
    inferssd_ci_test(test-server-fast-title test-server-fast-title)
    llama_build_and_test(ssd/test-server-cancel-abort.cpp)
    target_include_directories(test-server-cancel-abort PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-cancel-abort PRIVATE server-context)
    inferssd_ci_test(test-server-cancel-abort test-server-cancel-abort)
    llama_build_and_test(ssd/test-server-turn-memory.cpp)
    target_include_directories(test-server-turn-memory PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-turn-memory PRIVATE server-context)
    inferssd_ci_test(test-server-turn-memory test-server-turn-memory)
    llama_build_and_test(ssd/test-server-usage-events.cpp)
    target_include_directories(test-server-usage-events PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-usage-events PRIVATE server-context)
    inferssd_ci_test(test-server-usage-events test-server-usage-events)
    if (TARGET ggml-cpu AND NOT WIN32)
        add_executable(test-kv-cache-iswa-state-at ssd/test-kv-cache-iswa-state-at.cpp)
        target_include_directories(test-kv-cache-iswa-state-at PRIVATE ../src ../ggml/src)
        target_link_libraries(test-kv-cache-iswa-state-at PRIVATE llama ggml-cpu)
        target_compile_features(test-kv-cache-iswa-state-at PRIVATE cxx_std_17)
        add_test(NAME kv_cache_iswa_state_at COMMAND test-kv-cache-iswa-state-at)
        inferssd_ci_test(test-kv-cache-iswa-state-at kv_cache_iswa_state_at)
        add_executable(test-kv-cache-ple-image ssd/test-kv-cache-ple-image.cpp)
        target_include_directories(test-kv-cache-ple-image PRIVATE ../src ../ggml/src)
        target_link_libraries(test-kv-cache-ple-image PRIVATE llama ggml-cpu)
        target_compile_features(test-kv-cache-ple-image PRIVATE cxx_std_17)
        add_test(NAME kv_cache_ple_image COMMAND test-kv-cache-ple-image)
        inferssd_ci_test(test-kv-cache-ple-image kv_cache_ple_image)

        add_executable(test-kv-range-mask ssd/test-kv-range-mask.cpp)
        target_include_directories(test-kv-range-mask PRIVATE ../src ../ggml/src)
        target_link_libraries(test-kv-range-mask PRIVATE llama ggml-cpu)
        target_compile_features(test-kv-range-mask PRIVATE cxx_std_17)
        add_test(NAME kv_range_mask COMMAND test-kv-range-mask)
        inferssd_ci_test(test-kv-range-mask kv_range_mask)

        add_executable(test-fa-sparse-idx ssd/test-fa-sparse-idx.cpp)
        target_include_directories(test-fa-sparse-idx PRIVATE ../src ../ggml/src)
        target_link_libraries(test-fa-sparse-idx PRIVATE llama ggml-cpu)
        target_compile_features(test-fa-sparse-idx PRIVATE cxx_std_17)
        add_test(NAME fa_sparse_idx COMMAND test-fa-sparse-idx)
        inferssd_ci_test(test-fa-sparse-idx fa_sparse_idx)
    endif()
    llama_build_and_test(ssd/test-kimi-deepseek2-guards.cpp)
    target_include_directories(test-kimi-deepseek2-guards PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-cuda)
    inferssd_ci_test(test-kimi-deepseek2-guards test-kimi-deepseek2-guards)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-llama-archs.cpp)
    target_include_directories(test-llama-archs PRIVATE ../ggml/src)
    llama_test(test-llama-archs NAME test-gemma4-shared-kv ARGS --gemma4-shared-kv -s 42)
    inferssd_ci_test(test-llama-archs test-gemma4-shared-kv)
    foreach(kv_grow_arch llama qwen35moe deepseek41 qwen4exp)
        set(kv_grow_test test-kv-cache-grow-${kv_grow_arch})
        llama_test(test-llama-archs NAME ${kv_grow_test} ARGS --kv-grow -a ${kv_grow_arch} -s 42)
        # Each case uses four inference threads. The hosted macOS Metal backend cannot run these cases.
        set_tests_properties(${kv_grow_test} PROPERTIES PROCESSORS 4)
        if (NOT APPLE)
            inferssd_ci_test(test-llama-archs ${kv_grow_test})
        endif()
    endforeach()
    llama_test(test-llama-archs NAME test-dsv41-engram-layouts ARGS --engram-layouts -s 42)
    llama_test(test-llama-archs NAME test-llama-archs-dense-ssd ARGS --dense-ssd -s 42)
    llama_test(test-llama-archs NAME test-llama-archs-gpu-splits ARGS --gpu-splits -s 42)
    # On the hosted macOS runner's paravirtual GPU it aborts on a MUL_MAT the Metal backend does not encode.
    if (NOT APPLE)
        inferssd_ci_test(test-llama-archs test-dsv41-engram-layouts test-llama-archs-dense-ssd test-llama-archs-gpu-splits)
        llama_test(test-llama-archs NAME test-kimi-k3-roundtrip ARGS -a kimi-k3 -s 42)
        inferssd_ci_test(test-llama-archs test-kimi-k3-roundtrip)
        llama_test(test-llama-archs NAME test-ergo-roundtrip ARGS -a ergo -s 42)
        inferssd_ci_test(test-llama-archs test-ergo-roundtrip)
    endif()
    # NextN blocks: every architecture, on the CPU alone; with the expert store, the facts of a model with an MTP head
    if (LLAMA_SSD_STORE)
        target_compile_definitions(test-llama-archs PRIVATE LLAMA_SSD_STORE=1)
    endif()
    llama_test(test-llama-archs NAME test-llama-archs-nextn ARGS --nextn -s 42)
    inferssd_ci_test(test-llama-archs test-llama-archs-nextn)
    # a recurrent state kept inside a ubatch, on the CPU alone
    llama_test(test-llama-archs NAME test-llama-archs-keep-at ARGS --keep-at -s 42)
    inferssd_ci_test(test-llama-archs test-llama-archs-keep-at)
    # ... and random operations on it against a model of its rule, at fixed seeds
    llama_test(test-llama-archs NAME test-llama-archs-keep-random ARGS --keep-random)
    inferssd_ci_test(test-llama-archs test-llama-archs-keep-random)
    # an MTP head drafting after an image, from the position the server gives: qwen4exp on the CPU alone
    llama_test(test-llama-archs NAME test-llama-archs-mtp-media ARGS --mtp-media -s 42)
    inferssd_ci_test(test-llama-archs test-llama-archs-mtp-media)
    llama_test(test-llama-archs NAME test-inkling2-exps-scale ARGS --inkling2-exps-scale -s 42)
    inferssd_ci_test(test-llama-archs test-inkling2-exps-scale)
    llama_test(test-llama-archs NAME test-nemochonk ARGS -a nemochonk -s 42)
    inferssd_ci_test(test-llama-archs test-nemochonk)
    llama_test(test-llama-archs NAME test-nemochonk-ssd ARGS --nemochonk-ssd -s 42)
    inferssd_ci_test(test-llama-archs test-nemochonk-ssd)
    llama_test(test-llama-archs NAME test-inkling2-rel-bias-chunk ARGS --inkling2-rel-bias-chunk -s 42)
    inferssd_ci_test(test-llama-archs test-inkling2-rel-bias-chunk)
    llama_test(test-llama-archs NAME test-kpool-tiled-select ARGS --kpool-tiled-select -s 42 LABEL unit)
    inferssd_ci_test(test-llama-archs test-kpool-tiled-select)
    llama_test(test-llama-archs NAME test-dsa-tiled-select ARGS --dsa-tiled-select -s 42 LABEL unit)
    inferssd_ci_test(test-llama-archs test-dsa-tiled-select)
    llama_test(test-llama-archs NAME test-dsv4-tiled-select ARGS --dsv4-tiled-select -s 42 LABEL unit)
    inferssd_ci_test(test-llama-archs test-dsv4-tiled-select)
    # Not on Windows: exercises llama internal graph-builder classes not exported by llama.dll.
    if (UNIX)
        target_include_directories(test-llama-archs PRIVATE ../src)
        target_compile_definitions(test-llama-archs PRIVATE INFERSSD_TEST_LONG_CONTEXT_GRAPH=1)
        llama_test(test-llama-archs NAME test-long-context-graph ARGS --long-context-graph -s 42 LABEL unit)
        inferssd_ci_test(test-llama-archs test-long-context-graph)
    endif()
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_build_and_test(ssd/test-chat-literal.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
inferssd_ci_test(test-chat-literal test-chat-literal)
llama_build_and_test(ssd/test-chat-history-prefix.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
inferssd_ci_test(test-chat-history-prefix test-chat-history-prefix)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    add_test(
        NAME test-moe-copy-lru-sim
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/test-moe-copy-lru-sim.py ${PROJECT_SOURCE_DIR}/..)
    set_tests_properties(test-moe-copy-lru-sim PROPERTIES LABELS "python;ci")
endif()
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp)
llama_build_and_test(test-json-partial.cpp)
llama_build_and_test(test-log.cpp)
llama_build_and_test(test-log-timestamps.cpp)
inferssd_ci_test(test-log-timestamps test-log-timestamps)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)
llama_build_and_test(test-regex-partial.cpp)
llama_build_and_test(test-spec-adapt.cpp LABEL unit)
inferssd_ci_test(test-spec-adapt test-spec-adapt)

add_executable(test-speculative-suffix test-speculative-suffix.cpp)
target_compile_features(test-speculative-suffix PRIVATE cxx_std_17)
target_include_directories(test-speculative-suffix PRIVATE ../common)
add_test(NAME speculative_suffix COMMAND test-speculative-suffix)
set_tests_properties(speculative_suffix PROPERTIES LABELS "unit")
inferssd_ci_test(test-speculative-suffix speculative_suffix)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "tinyllamas/stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "tinyllamas/stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

llama_build_and_test(test-thread-safety.cpp ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES
    FIXTURES_REQUIRED test-download-model
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=0")

llama_build_and_test(test-arg-parser.cpp)
llama_test(test-arg-parser NAME test-ple-args ARGS --ple-only)
inferssd_ci_test(test-arg-parser test-ple-args)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp)
endif()
llama_build_and_test(test-gguf.cpp)
llama_build_and_test(test-cpu-softplus.cpp LABEL unit)
llama_build_and_test(ssd/test-moe-router-norm.cpp LABEL unit)
target_include_directories(test-moe-router-norm PRIVATE ../src)
inferssd_ci_test(test-cpu-softplus test-cpu-softplus)
inferssd_ci_test(test-moe-router-norm test-moe-router-norm)
llama_build(ssd/test-model-mlock-buffers.cpp)
target_include_directories(test-model-mlock-buffers PRIVATE ../src ../ggml/src)
target_compile_features(test-model-mlock-buffers PRIVATE cxx_std_17)
foreach(mlock_case single split unlocked no-alloc)
    llama_test(test-model-mlock-buffers NAME model_mlock_${mlock_case}
        ARGS ${mlock_case} "${CMAKE_CURRENT_BINARY_DIR}/test-model-mlock-${mlock_case}.gguf")
endforeach()
inferssd_ci_test(test-model-mlock-buffers
    model_mlock_single model_mlock_split model_mlock_unlocked model_mlock_no-alloc)
llama_build_and_test(ssd/test-dsv41-engram.cpp)
target_include_directories(test-dsv41-engram PRIVATE ../src)
inferssd_ci_test(test-dsv41-engram test-dsv41-engram)

add_executable(test-llama-file-direct ssd/test-llama-file-direct.cpp ../src/llama-mmap.cpp ../src/llama-impl.cpp)
target_compile_features(test-llama-file-direct PRIVATE cxx_std_17)
target_include_directories(test-llama-file-direct PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test-llama-file-direct PRIVATE ggml-base Threads::Threads)
add_test(NAME test-llama-file-direct COMMAND test-llama-file-direct)
set_property(TEST test-llama-file-direct PROPERTY LABELS main)

add_executable(test-ssd-expert-homes ssd/test-ssd-expert-homes.cpp ../src/ssd/expert-homes.cpp ../src/llama-mmap.cpp ../src/llama-impl.cpp)
target_compile_features(test-ssd-expert-homes PRIVATE cxx_std_17)
target_include_directories(test-ssd-expert-homes PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-ssd-expert-homes PRIVATE ggml-base ggml-ssd Threads::Threads)
add_test(NAME ssd_expert_homes COMMAND test-ssd-expert-homes)
set_tests_properties(ssd_expert_homes PROPERTIES LABELS main)
inferssd_ci_test(test-ssd-expert-homes ssd_expert_homes)
inferssd_ci_test(test-llama-file-direct test-llama-file-direct)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build(ssd/test-llama-mmap-random.cpp)
    target_include_directories(test-llama-mmap-random PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-llama-mmap-random)
    inferssd_ci_test(test-llama-mmap-random test-llama-mmap-random)
    llama_build(ssd/test-dsv41-candidate.cpp)
    target_include_directories(test-dsv41-candidate PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-dsv41-candidate)
    inferssd_ci_test(test-dsv41-candidate test-dsv41-candidate)
endif()

if (APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build(ssd/test-llama-mmap-dontneed.cpp)
    target_include_directories(test-llama-mmap-dontneed PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_test(test-llama-mmap-dontneed)
    inferssd_ci_test(test-llama-mmap-dontneed test-llama-mmap-dontneed)
endif()

set(LLAMA_BACKEND_OPS_SMOKE_FILTER
    "DSV4_HC_PRE(n_embd=64,hc_mult=4,n_tokens=1,gated=0,slice=0),\
MUL_MAT(type_a=iq4_xs,type_b=f32,m=16,n=1,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1),\
MUL_MAT(type_a=iq1_s,type_b=f32,m=16,n=1,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1),\
MUL_MAT(type_a=iq1_m,type_b=f32,m=16,n=1,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1),\
MUL_MAT(type_a=q2_K,type_b=f32,m=16,n=1,k=256,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1),\
MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256),\
MUL_MAT_ID(type_a=iq1_s,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256),\
MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256),\
MUL_MAT_ID(type_a=q2_K,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256),\
MUL_MAT_ID(type_a=q3_K,type_b=f32,n_mats=4,n_used=2,b=0,m=512,n=1,k=256)")
llama_build(test-backend-ops.cpp get-model.cpp)
llama_test(test-backend-ops ARGS test -o "${LLAMA_BACKEND_OPS_SMOKE_FILTER}")
llama_test(test-backend-ops NAME test-backend-ops-full LABEL backend-full ARGS test)

llama_build_and_test(test-model-load-cancel.cpp LABEL "model")
llama_build_and_test(test-autorelease.cpp       LABEL "model")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

if (NOT GGML_BACKEND_DL)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp)
    llama_build_and_test(test-quantize-fns.cpp)
    llama_build_and_test(test-quantize-perf.cpp)
    llama_build(ssd/test-q2-vecdot-bench.cpp)
    target_compile_options(test-q2-vecdot-bench PRIVATE -march=native)
    llama_build_and_test(test-rope.cpp)
endif()

# libmtmd
set(LLAMA_TEST_NAME test-mtmd-c-api)
llama_build_and_test(test-mtmd-c-api.c)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # uses mtmd internals that are not exported from a Windows DLL
    llama_build_and_test(test-mtmd-pixtral-resize.cpp)
    target_include_directories(test-mtmd-pixtral-resize PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_link_libraries(test-mtmd-pixtral-resize PRIVATE mtmd)
    inferssd_ci_test(test-mtmd-pixtral-resize test-mtmd-pixtral-resize)
endif()

llama_build_and_test(ssd/test-mmproj-elastic-headroom.cpp)
target_include_directories(test-mmproj-elastic-headroom PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-mmproj-elastic-headroom PRIVATE mtmd)
inferssd_ci_test(test-mmproj-elastic-headroom test-mmproj-elastic-headroom)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data LABEL "model")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp LABEL "model")
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

llama_build_and_test(test-alloc.cpp)
target_include_directories(test-alloc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(ssd/test-graph-overhead.cpp)
set_tests_properties(test-graph-overhead PROPERTIES LABELS unit)
inferssd_ci_test(test-graph-overhead test-graph-overhead)
llama_build_and_test(ssd/test-growable-graph.cpp)
target_include_directories(test-growable-graph PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-growable-graph PROPERTIES LABELS unit)
inferssd_ci_test(test-growable-graph test-growable-graph)

llama_build(export-graph-ops.cpp)
target_include_directories(export-graph-ops PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
if (TARGET gguf-model-data)
    target_link_libraries(export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# unit: model-free tests that require neither a GPU nor cgroup setup.
# Keep this list explicit: other synthetic tests may still require Linux I/O facilities.
foreach(unit_test ssd_prefill_cost test-reasoning-budget
                  test-server-runtime-routing test-server-reasoning-effort test-server-usage-events
                  test-dsv41-engram
                  kv_cache_iswa_state_at kv_cache_ple_image)
    if (TEST ${unit_test})
        set_property(TEST ${unit_test} APPEND PROPERTY LABELS unit)
    endif()
endforeach()

# Registered SSD executor fixtures are environment-dependent even without models: device needs a
# direct-I/O fixture file and the OS read ring; the RAM cache cases also need a finite memory
# envelope, labelled cgroup on Linux (a cgroup v2 memory.max) and envelope on macOS and Windows
# (the native ledger's, always present). Keep the portable policy/graph tests separate.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(ssd_envelope_label cgroup)
else()
    set(ssd_envelope_label envelope)
endif()
get_property(ssdash_registered_tests DIRECTORY PROPERTY TESTS)
foreach(resource_test IN LISTS ssdash_registered_tests)
    if (resource_test MATCHES "^(ssd_cpu_sink|ssd_cpu_prefill|ssd_prefetch_tier|dsv41_q2_cpu_sink_decode)")
        # The load-hold and work-buffer cases need about 1.5 GiB of host room that stays put while they run. On the
        # hosted macOS runner that room is the free memory of a 7 GB machine, and they do not always find it.
        if (NOT (APPLE AND resource_test MATCHES "^ssd_cpu_sink_(cache_load|work_reclaim)$"))
            set_property(TEST ${resource_test} APPEND PROPERTY LABELS ci)
        endif()
        if (resource_test MATCHES "^ssd_cpu_prefill_graph$")
            set_property(TEST ${resource_test} APPEND PROPERTY LABELS unit)
        else()
            set_property(TEST ${resource_test} APPEND PROPERTY LABELS device)
            set_property(TEST ${resource_test} PROPERTY SKIP_RETURN_CODE 77)
            if (NOT resource_test MATCHES "^(ssd_cpu_sink|ssd_cpu_sink_schedule_invalid|ssd_cpu_sink_threadpool|ssd_cpu_sink_threadpool_poll|ssd_cpu_sink_swiglu|ssd_cpu_sink_swiglu_ordinary|ssd_cpu_sink_swiglu_q2|ssd_cpu_sink_swiglu_q2_ordinary|ssd_cpu_sink_swiglu_workspace_.*|ssd_cpu_sink_registered|ssd_cpu_sink_trace_profile|dsv41_q2_cpu_sink_decode|ssd_cpu_prefill|ssd_cpu_prefill_registered)$")
                set_property(TEST ${resource_test} APPEND PROPERTY LABELS ${ssd_envelope_label})
            endif()
        endif()
    endif()
endforeach()
foreach(ssd_executable test-ssd-cpu-sink test-ssd-cpu-prefill test-ssd-cpu-prefill-graph test-ssd-prefetch-tier
        test-ssd-rows-tier)
    if (TARGET ${ssd_executable})
        add_dependencies(inferssd-ci-tests ${ssd_executable})
    endif()
endforeach()
foreach(gpu_test dsv41_q2_pack_load ssd_dense_stream)
    if (TEST ${gpu_test})
        set_property(TEST ${gpu_test} APPEND PROPERTY LABELS gpu)
    endif()
endforeach()

# The Vulkan backend keeps a discrete GPU under Linux runtime power management awake while it uses it (an owned
# GPU whose power/control is "auto"; not in ctest).
if (GGML_VULKAN AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-vulkan-keep-awake test-vulkan-keep-awake.cpp)
    target_link_libraries(test-vulkan-keep-awake PRIVATE ggml)
endif()

# The legacy fixtures keep their Linux scope: they model Linux CUDA provider
# publication with dlopen, O_DIRECT and raw descriptors.
if(TARGET ggml-ssd-c0-store AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The fixed extraction reference is test-only and never a production input.
    add_subdirectory(ssd/fixtures/c0-store ${CMAKE_CURRENT_BINARY_DIR}/ssd-store)
endif()
