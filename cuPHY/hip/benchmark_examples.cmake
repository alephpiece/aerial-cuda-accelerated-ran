# Additional original example entry points. No PHY algorithm is replaced.
foreach(entry IN ITEMS
    "pucch_F0_receiver|cuphy_ex_pucch_F0_receiver.cpp|pucch_f0"
    "pucch_F1_receiver|cuphy_ex_pucch_F1_receiver.cpp|pucch_f1"
    "pucch_F234_uci_seg|cuphy_ex_pucch_F234_uciSeg.cpp|pucch_uci_seg"
    "pucch_F2_front_end|cuphy_ex_pucch_F2_front_end.cpp|pucch_f2_front_end"
    "pucch_F3_front_end|cuphy_ex_pucch_F3_front_end.cpp|pucch_f3_front_end"
    "pucch_F3_segLLRs|cuphy_ex_pucch_F3_segLLRs.cpp|pucch_f3_seg_llrs")
    string(REPLACE "|" ";" fields "${entry}")
    list(GET fields 0 example)
    list(GET fields 1 source)
    list(GET fields 2 name)
    add_cuphy_hip_tv_runner(cuphy_hip_${name} ${example} ${source} WITH_DATASETS)
    target_sources(cuphy_hip_${name} PRIVATE $<TARGET_OBJECTS:cuphy_hip_pucch_objects>)
    target_link_libraries(cuphy_hip_${name} PRIVATE
        "-Wl,--start-group" cuphy_hip_core_archive cuphy_hip_tv_host
        cuphy_hip_components "-Wl,--end-group")
endforeach()

add_cuphy_hip_tv_runner(cuphy_hip_sym_demod sym_demod cuphy_ex_sym_demod.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_test_example test_example main.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_graphs_example graphs graphs.cu)
set_source_files_properties(${HIP_TREE}/examples/graphs/graphs.cu PROPERTIES LANGUAGE HIP)

add_cuphy_hip_tv_runner(cuphy_hip_ldpc_example error_correction cuphy_ex_ldpc.cpp)
target_sources(cuphy_hip_ldpc_example PRIVATE
    ${HIP_TREE}/examples/error_correction/ldpc_decode_test_vec.cpp
    ${HIP_TREE}/examples/error_correction/ldpc_decode_test_vec_file.cpp
    ${HIP_TREE}/examples/error_correction/ldpc_decode_test_vec_gen.cpp)
target_link_libraries(cuphy_hip_ldpc_example PRIVATE
    "-Wl,--start-group" cuphy_hip_core_archive cuphy_hip_tv_host
    cuphy_hip_components "-Wl,--end-group")

option(CUPHY_HIP_BENCHMARK_STDIO_LOG "Expose original example log messages for benchmark audits" OFF)
if(CUPHY_HIP_BENCHMARK_STDIO_LOG)
    get_property(benchmark_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS benchmark_targets)
        get_target_property(target_type ${target} TYPE)
        # The HDF5 structure scanner is a CPU-only utility and does not link
        # the HIP or nvlog interfaces used by this forced benchmark header.
        if(target_type STREQUAL "EXECUTABLE" AND target MATCHES "^cuphy_hip_"
           AND NOT target STREQUAL "cuphy_hip_hdf5_scan")
            target_compile_options(${target} PRIVATE -include${HIP_ROOT}/benchmark_log.hpp)
        endif()
    endforeach()
    target_compile_options(cuphy_hip_tv_datasets PRIVATE -include${HIP_ROOT}/benchmark_log.hpp)
endif()
