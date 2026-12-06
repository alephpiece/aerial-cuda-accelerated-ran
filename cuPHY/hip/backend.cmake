# HIP component backend. Generated sources remain inside the build directory.
set(CMAKE_HIP_ARCHITECTURES gfx936 CACHE STRING "Target DCU architectures")
set(CMAKE_HIP_COMPILER_ROCM_ROOT /opt/dtk CACHE PATH "DTK root")
set(CMAKE_HIP_COMPILER /opt/dtk/llvm/bin/clang++ CACHE FILEPATH "HIP compiler")
project(cuPHY_HIP LANGUAGES C CXX HIP)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
list(APPEND CMAKE_PREFIX_PATH /opt/dtk)
find_package(hip REQUIRED CONFIG)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(yaml-cpp REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C)
set(HIP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/hip)
find_path(FMT_INCLUDE_DIR NAMES fmt/format.h REQUIRED)
find_path(GSL_LITE_INCLUDE_DIR NAMES gsl/gsl-lite.hpp REQUIRED)
set(HIP_TREE ${CMAKE_CURRENT_BINARY_DIR}/hip_source)
set(CUPHY_HIPIFY_TABLE "${CMAKE_HIP_COMPILER_ROCM_ROOT}/bin/hipify" CACHE FILEPATH
    "DTK hipify script containing the CUDA-to-HIP mapping table")
set(LUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/LUTS)
file(MAKE_DIRECTORY "${LUT_DIR}")

# Generate the source mirror from a single file list. Track additions and
# removals in CMake and keep the original files as Ninja dependencies.
set(HIP_SOURCE_PATTERNS)
foreach(dir IN ITEMS src examples util nvlog test)
    foreach(ext IN ITEMS cu cuh h hpp cpp c tpp)
        list(APPEND HIP_SOURCE_PATTERNS "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/*.${ext}")
    endforeach()
endforeach()
file(GLOB_RECURSE HIP_INPUTS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    CONFIGURE_DEPENDS ${HIP_SOURCE_PATTERNS})
list(FILTER HIP_INPUTS EXCLUDE REGEX "(^|/)build[^/]*(/|$)")

set(HIP_INPUT_LIST "${CMAKE_CURRENT_BINARY_DIR}/hip-inputs.txt")
string(REPLACE ";" "\n" HIP_INPUT_LIST_CONTENT "${HIP_INPUTS}")
file(GENERATE OUTPUT "${HIP_INPUT_LIST}" CONTENT "${HIP_INPUT_LIST_CONTENT}\n")

set(HIP_INPUT_FILES ${HIP_INPUTS})
list(TRANSFORM HIP_INPUT_FILES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
set(HIP_GENERATED_FILES ${HIP_INPUTS})
list(TRANSFORM HIP_GENERATED_FILES PREPEND "${HIP_TREE}/")
set(HIP_INVENTORY "${HIP_TREE}/migration_inventory.json")
add_custom_command(
    OUTPUT "${HIP_INVENTORY}" "${HIP_TREE}/ldpc_reference.hpp"
    BYPRODUCTS ${HIP_GENERATED_FILES}
    COMMAND ${Python3_EXECUTABLE} "${HIP_ROOT}/prepare.py"
        --source "${CMAKE_CURRENT_SOURCE_DIR}" --output "${HIP_TREE}"
        --hipify "${CUPHY_HIPIFY_TABLE}" --input-list "${HIP_INPUT_LIST}"
    DEPENDS ${HIP_INPUT_FILES} "${HIP_INPUT_LIST}" "${HIP_ROOT}/prepare.py" "${CUPHY_HIPIFY_TABLE}"
    VERBATIM)

set(HIP_FFT_TWIDDLES "${LUT_DIR}/cuphy_hip/fft_twiddles.hpp")
add_custom_command(OUTPUT "${HIP_FFT_TWIDDLES}"
    COMMAND ${Python3_EXECUTABLE} "${HIP_ROOT}/generate_fft_twiddles.py" --output "${HIP_FFT_TWIDDLES}"
    DEPENDS "${HIP_ROOT}/generate_fft_twiddles.py"
    VERBATIM)
add_custom_target(cuphy_hip_sources DEPENDS "${HIP_INVENTORY}" "${HIP_FFT_TWIDDLES}")
set(NVIPC_FMTLOG_ENABLE OFF)
add_subdirectory(nvlog)
add_library(cuphy_hip_build INTERFACE)
add_dependencies(cuphy_hip_build cuphy_hip_sources)
file(GLOB HIP_COMPONENT_DIRS LIST_DIRECTORIES true RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cuphy/*")
foreach(dir IN LISTS HIP_COMPONENT_DIRS)
    if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${dir}")
        target_include_directories(cuphy_hip_build INTERFACE "${HIP_TREE}/${dir}")
    endif()
endforeach()
target_include_directories(cuphy_hip_build INTERFACE
    ${HIP_ROOT} ${HIP_TREE}/src/cuphy ${HIP_TREE}/examples/common
    ${HIP_TREE}/src/compression_decompression
    ${HIP_TREE}/util/aerial_utils ${HIP_TREE}/nvlog/include
    ${CMAKE_CURRENT_BINARY_DIR}/LUTS
    "${FMT_INCLUDE_DIR}" "${GSL_LITE_INCLUDE_DIR}" ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_build INTERFACE
    $<$<COMPILE_LANGUAGE:HIP>:-include${HIP_ROOT}/runtime.hpp;--gpu-max-threads-per-block=1024>)
target_compile_definitions(cuphy_hip_build INTERFACE gsl_FEATURE_GSL_LITE_NAMESPACE=1)
target_link_libraries(cuphy_hip_build INTERFACE hip::host nvlog)
add_library(aerial_utils_hip STATIC ${HIP_TREE}/util/aerial_utils/memfoot_global.cpp)
set_source_files_properties(${HIP_TREE}/util/aerial_utils/memfoot_global.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(aerial_utils_hip PUBLIC cuphy_hip_build)
add_executable(cuphy_hip_gen_luts ${HIP_TREE}/src/cuphy/crc/gen_crc_LUTs.cpp)
set_source_files_properties(${HIP_TREE}/src/cuphy/crc/gen_crc_LUTs.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(cuphy_hip_gen_luts PRIVATE cuphy_hip_build)
set(LUT_FILES G_CRC_24_A_P_LUT.h G_CRC_24_B_P_LUT.h G_CRC_16_P_LUT.h GOLD_1_SEQ_LUT.h GOLD_2_32_P_LUT.h)
list(TRANSFORM LUT_FILES PREPEND ${LUT_DIR}/)
add_custom_command(OUTPUT ${LUT_FILES} COMMAND cuphy_hip_gen_luts ${LUT_DIR}
    DEPENDS cuphy_hip_gen_luts VERBATIM)
add_custom_target(cuphy_hip_luts DEPENDS ${LUT_FILES})

add_executable(cuphy_hip_gen_pucch_luts
    ${HIP_TREE}/src/cuphy/pucch_receiver/gen_pucch_receiver_LUTs.cpp)
set_source_files_properties(
    ${HIP_TREE}/src/cuphy/pucch_receiver/gen_pucch_receiver_LUTs.cpp
    PROPERTIES LANGUAGE HIP)
target_link_libraries(cuphy_hip_gen_pucch_luts PRIVATE cuphy_hip_build aerial_utils_hip)
set(PUCCH_LUT_FILES
    PUCCH_RECEIVER_F1_TOCC_VALUES_LUT.h
    PUCCH_RECEIVER_F1_TIME_SHIFT_SEQ_VALUES_LUT.h
    PUCCH_RECEIVER_F1_PAPR_SEQ_VALUES_LUT.h)
list(TRANSFORM PUCCH_LUT_FILES PREPEND ${LUT_DIR}/)
add_custom_command(OUTPUT ${PUCCH_LUT_FILES}
    COMMAND cuphy_hip_gen_pucch_luts ${LUT_DIR}
    DEPENDS cuphy_hip_gen_pucch_luts VERBATIM)
add_custom_target(cuphy_hip_pucch_luts DEPENDS ${PUCCH_LUT_FILES})

set(HIP_COMPONENT_SOURCES
    tensor_desc.cpp variant.cpp
    tensor_fill.cu tensor_tile.cu tensor_elementwise.cu tensor_reduction.cu
    bfc/bfc.cu
    convert_tensor.cu modulation_mapper/modulation_mapper.cu
    pdcch/embed_pdcch_tf_signal.cu csirs/csirs_tf_signal.cu ss/ss.cu
    csirs_rx/csirs_rx.cu
    pdsch_dmrs/pdsch_dmrs.cu empty_kernels.cu
    cfo_ta_est/cfo_ta_est.cu srs_chEst/srs_chEst.cu
    srstx/srstx_tf_signal.cu
    rng/rng.cu error_correction/ldpc_encode.cu
    channel_est/channel_est.cu polar_encoder/polar_encoder.cu
    ch_est/chest_factory.cpp ch_est/ch_est.cu
    ch_est/ch_est_stream.cpp ch_est/ch_est_graph_mgr.cpp
    pusch_start_kernels.cu
    pusch_noise_intf_est/pusch_noise_intf_est.cu
    channel_eq/channel_eq.cu soft_demapper/soft_demapper.cu
    comp_cwTreeTypes/comp_cwTreeTypes.cu polar_decoder/polar_decoder.cu
    simplex_decoder/simplex_decoder.cu
    polar_seg_deRm_deItl/polar_seg_deRm_deItl.cu
    pucch_F234_uci_seg/pucch_F234_uci_seg.cu
    pucch_F3_front_end/pucch_F3_csi2Ctrl.cu pucch_F3_front_end/pucch_F3_segLLRs.cu
    uci_on_pusch/uciOnPusch_csi2Ctrl.cu
    uci_on_pusch/uciOnPusch_segLLRs0.cu
    uci_on_pusch/uciOnPusch_segLLRs1.cu
    uci_on_pusch/uciOnPusch_segLLRs2.cu copy_kernel.cu
    descrambling/descrambling.cu rate_matching/rate_matching.cu
    dl_rate_matching/dl_rate_matching.cu)
list(TRANSFORM HIP_COMPONENT_SOURCES PREPEND ${HIP_TREE}/src/cuphy/)
set_source_files_properties(${HIP_COMPONENT_SOURCES} PROPERTIES LANGUAGE HIP)
# Match the upstream CUDA build's --use_fast_math policy for the selected
# kernels.  Clang's HIP spelling is -ffast-math; keeping the same per-source
# scope avoids changing LDPC/CRC integer semantics.
foreach(source IN ITEMS
    pucch_receiver/pucch_receiver.cu
    prach_receiver/prach_receiver.cu
    ss/ss.cu
    srs_chEst/srs_chEst.cu
    channel_eq/channel_eq.cu
    ch_est/ch_est.cu
    pusch_noise_intf_est/pusch_noise_intf_est.cu
    pusch_rssi/pusch_rssi.cu)
    set_property(SOURCE ${HIP_TREE}/src/cuphy/${source} APPEND
        PROPERTY COMPILE_OPTIONS -ffast-math)
endforeach()
# Native Wave64 tile synchronization retains memory fences and existing CTAs.
foreach(source IN ITEMS bfc/bfc.cu polar_encoder/polar_encoder.cu
                        pucch_F0_receiver/pucch_F0_receiver.cu)
    set_property(SOURCE ${HIP_TREE}/src/cuphy/${source} APPEND
        PROPERTY COMPILE_DEFINITIONS CUPHY_HIP_NATIVE_CG_SYNC=1)
endforeach()
set_property(SOURCE ${HIP_TREE}/src/cuphy/ch_est/ch_est.cu APPEND
    PROPERTY COMPILE_DEFINITIONS FMT_HEADER_ONLY=1)
add_library(cuphy_hip_components STATIC ${HIP_COMPONENT_SOURCES})
target_sources(cuphy_hip_components PRIVATE ${HIP_ROOT}/mapped_copy.hip)
add_dependencies(cuphy_hip_components cuphy_hip_luts cuphy_hip_pucch_luts)
target_link_libraries(cuphy_hip_components PUBLIC cuphy_hip_build aerial_utils_hip)
target_compile_definitions(cuphy_hip_components PRIVATE CUPHY_HIP_NO_TRT=1)

# Build each active CUDA translation unit into real gfx936 device code. Keep
# this separate from the runnable component library until its host-side
# pipeline dependencies and integration vectors are ported as well.
set(HIP_CORE_CUDA ${HIP_INPUTS})
list(FILTER HIP_CORE_CUDA INCLUDE REGEX "^src/cuphy/.*\\.cu$")
list(TRANSFORM HIP_CORE_CUDA PREPEND "${HIP_TREE}/")
list(FILTER HIP_CORE_CUDA EXCLUDE REGEX "/attic/|/ldpc_cubin_wrappers/|/ldpc2_global\\.cu$")
# These translation units belong to the upstream standalone GoogleTest executables.
list(REMOVE_ITEM HIP_CORE_CUDA
    ${HIP_TREE}/src/cuphy/crc/crcTest.cu
    ${HIP_TREE}/src/cuphy/crc/prepareCrcBuffersTest.cu)
set_source_files_properties(${HIP_CORE_CUDA} PROPERTIES LANGUAGE HIP)
add_library(cuphy_hip_core_objects OBJECT EXCLUDE_FROM_ALL ${HIP_CORE_CUDA})
add_dependencies(cuphy_hip_core_objects cuphy_hip_luts cuphy_hip_pucch_luts)
target_link_libraries(cuphy_hip_core_objects PRIVATE cuphy_hip_build aerial_utils_hip)
target_compile_definitions(cuphy_hip_core_objects PRIVATE
    FMT_HEADER_ONLY=1 CUPHY_HIP_NO_TRT=1)
add_library(cuphy_hip_core_archive STATIC EXCLUDE_FROM_ALL
    $<TARGET_OBJECTS:cuphy_hip_core_objects>)
target_link_libraries(cuphy_hip_core_archive PUBLIC cuphy_hip_build aerial_utils_hip)

# Standalone PUCCH TV runner following the upstream quickstart interface.
# Keep this target separate so the component and device-code validation targets
# remain usable even when a deployment does not install HDF5 test-vector data.
set(HIP_PUCCH_CUDA_SOURCES
    pucch_F0_receiver/pucch_F0_receiver.cu
    pucch_F1_receiver/pucch_F1_receiver.cu
    pucch_F234_uci_seg/pucch_F234_uci_seg.cu
    pucch_F2_front_end/pucch_F2_front_end.cu
    pucch_F3_front_end/pucch_F3_front_end.cu
    pucch_F3_front_end/pucch_F3_csi2Ctrl.cu
    pucch_F3_front_end/pucch_F3_segLLRs.cu
    pucch_receiver/pucch_receiver.cu
    pucch_receiver/rm_decoder.cu
    soft_demapper/soft_demapper.cu)
list(TRANSFORM HIP_PUCCH_CUDA_SOURCES PREPEND ${HIP_TREE}/src/cuphy/)
set_source_files_properties(${HIP_PUCCH_CUDA_SOURCES} PROPERTIES LANGUAGE HIP)
add_library(cuphy_hip_pucch_objects OBJECT EXCLUDE_FROM_ALL ${HIP_PUCCH_CUDA_SOURCES})
add_dependencies(cuphy_hip_pucch_objects cuphy_hip_luts cuphy_hip_pucch_luts)
target_link_libraries(cuphy_hip_pucch_objects PRIVATE cuphy_hip_build aerial_utils_hip)
target_compile_definitions(cuphy_hip_pucch_objects PRIVATE FMT_HEADER_ONLY=1)
target_compile_options(cuphy_hip_pucch_objects PRIVATE -ffunction-sections -fdata-sections)

add_executable(cuphy_hip_pucch_rx_pipeline EXCLUDE_FROM_ALL
    $<TARGET_OBJECTS:cuphy_hip_pucch_objects>
    ${HIP_TREE}/examples/pucch_rx_pipeline/cuphy_ex_pucch_rx_pipeline.cpp
    ${HIP_TREE}/examples/common/datasets.cpp
    ${HIP_TREE}/src/cuphy_channels/pucch_rx.cpp
    ${HIP_TREE}/src/cuphy_hdf5/cuphy_hdf5.cpp
    ${HIP_TREE}/src/cuphy/cuphy.cpp
    ${HIP_TREE}/src/cuphy/cuphy_common.cpp
    ${HIP_TREE}/src/cuphy/cuphy_context.cpp
    ${HIP_TREE}/src/cuphy/device.cpp
    ${HIP_TREE}/src/cuphy/convert_tensor.cu
    ${HIP_ROOT}/nvlog_compat.cpp)
set_source_files_properties(${HIP_TREE}/src/cuphy/cuphy.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(cuphy_hip_pucch_rx_pipeline PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_pucch_rx_pipeline PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_pucch_rx_pipeline PRIVATE FMT_HEADER_ONLY=1)
target_link_options(cuphy_hip_pucch_rx_pipeline PRIVATE -Wl,--gc-sections)
target_link_libraries(cuphy_hip_pucch_rx_pipeline PRIVATE
    cuphy_hip_components aerial_utils_hip
    hip::host nvlog yaml-cpp ${HDF5_C_LIBRARIES} pthread)

# Host-side cuPHY API used by the small, single-component TV programs.  Keep
# every function in its own ELF section: cuphy.cpp exposes the whole public API
# and many of those entry points belong to pipelines that a component runner
# does not use yet.
add_library(cuphy_hip_tv_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_hdf5/cuphy_hdf5.cpp
    ${HIP_TREE}/src/cuphy/cuphy.cpp
    ${HIP_TREE}/src/cuphy/cuphy_common.cpp
    ${HIP_TREE}/src/cuphy/cuphy_context.cpp
    ${HIP_TREE}/src/cuphy/cuphy_ldpc.cpp
    ${HIP_TREE}/src/cuphy/ldpc/ldpc_api.cpp
    ${HIP_TREE}/src/cuphy/error_correction/ldpc.cpp
    ${HIP_TREE}/src/cuphy/error_correction/ldpc2_bg_desc.cpp
    ${HIP_TREE}/src/cuphy/error_correction/ldpc2_bg_desc_half2.cpp
    ${HIP_TREE}/src/cuphy/device.cpp
    ${HIP_ROOT}/nvlog_compat.cpp)
set_source_files_properties(${HIP_TREE}/src/cuphy/cuphy.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(cuphy_hip_tv_host PUBLIC
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_tv_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_tv_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_tv_host PUBLIC
    cuphy_hip_build aerial_utils_hip hip::host nvlog yaml-cpp
    ${HDF5_C_LIBRARIES} pthread)

function(add_cuphy_hip_tv_runner target example source)
    add_executable(${target} EXCLUDE_FROM_ALL
        ${HIP_TREE}/examples/${example}/${source})
    target_include_directories(${target} PRIVATE
        ${HIP_ROOT}/compat
        ${HIP_TREE}/examples/${example}
        ${HIP_TREE}/examples/common
        ${HIP_TREE}/src/cuphy_channels
        ${HIP_TREE}/src/cuphy_hdf5
        ${HIP_TREE}/src/cuphy_pusch
        ${HDF5_INCLUDE_DIRS})
    target_compile_options(${target} PRIVATE
        -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
    target_compile_definitions(${target} PRIVATE FMT_HEADER_ONLY=1)
    target_link_options(${target} PRIVATE -Wl,--gc-sections)
    target_link_libraries(${target} PRIVATE
        cuphy_hip_tv_host cuphy_hip_components)
    if(ARGN)
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:cuphy_hip_tv_datasets>)
    endif()
endfunction()

add_library(cuphy_hip_tv_datasets OBJECT EXCLUDE_FROM_ALL
    ${HIP_TREE}/examples/common/datasets.cpp)
target_include_directories(cuphy_hip_tv_datasets PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_tv_datasets PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_tv_datasets PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_tv_datasets PRIVATE cuphy_hip_build)

add_cuphy_hip_tv_runner(cuphy_hip_ldpc_encode
    ldpc_encode ldpc_encode.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_modulation_mapper
    modulation_mapper modulation_mapper.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_channel_estimation
    channel_estimation cuphy_ex_channel_est.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_polar_encoder
    polar_encoder cuphy_ex_polar_encoder.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_polar_decoder
    polar_decoder cuphy_ex_polar_decoder.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_comp_cw_tree_types
    comp_cwTreeTypes cuphy_ex_comp_cwTreeTypes.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_simplex_decoder
    simplex_decoder cuphy_ex_simplex_decoder.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_polar_seg_derm_deitl
    polar_seg_deRm_deItl cuphy_ex_polar_seg_deRm_deItl.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_dl_rate_matching
    dl_rate_matching dl_rate_matching.cpp)
add_cuphy_hip_tv_runner(cuphy_hip_uci_csi2_ctrl
    uciOnPusch_csi2_ctrl cuphy_ex_uciOnPusch_csi2_ctrl.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_uci_deseg_part0
    uciOnPusch_deSeg_part0 cuphy_ex_uciOnPusch_deSeg_part0.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_uci_deseg_part2
    uciOnPusch_deSeg_part2 cuphy_ex_uciOnPusch_deSeg_part2.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_uci_deratematch
    uci_on_pusch_deRm cuphy_ex_uci_on_pusch_deRm.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_pusch_rate_match
    pusch_rateMatch cuphy_ex_pusch_rateMatch.cpp WITH_DATASETS)

add_library(cuphy_hip_pusch_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/pusch_rx.cpp)
target_include_directories(cuphy_hip_pusch_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_pusch_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_pusch_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_pusch_host PRIVATE cuphy_hip_tv_host cuphy_hip_components)

# Keep a throughput-oriented PUSCH host variant for larger slots.  The
# latency runner below uses the primary-stream variant because HIP event/wait
# overhead dominates the tiny TV7018 workload.
add_library(cuphy_hip_pusch_host_multistream STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/pusch_rx.cpp)
target_include_directories(cuphy_hip_pusch_host_multistream PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_pusch_host_multistream PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_pusch_host_multistream PRIVATE
    FMT_HEADER_ONLY=1 CUPHY_HIP_PUSCH_ENABLE_MULTI_STREAM=1)
target_link_libraries(cuphy_hip_pusch_host_multistream PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
foreach(target IN ITEMS
    cuphy_hip_uci_csi2_ctrl cuphy_hip_uci_deseg_part0
    cuphy_hip_uci_deseg_part2 cuphy_hip_uci_deratematch
    cuphy_hip_pusch_rate_match)
    target_link_libraries(${target} PRIVATE cuphy_hip_pusch_host)
endforeach()

add_cuphy_hip_tv_runner(cuphy_hip_ch_est ch_est
    cuphy_ex_ch_est.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_channel_eq channel_eq
    cuphy_ex_channel_eq.cpp WITH_DATASETS)
foreach(target IN ITEMS cuphy_hip_ch_est cuphy_hip_channel_eq)
    target_link_libraries(${target} PRIVATE cuphy_hip_pusch_host)
endforeach()

add_library(cuphy_hip_bfw_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/bfw_tx.cpp)
target_include_directories(cuphy_hip_bfw_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_bfw_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_bfw_host PRIVATE
    FMT_HEADER_ONLY=1 cudaMemoryTypeUnregistered=hipMemoryTypeUnregistered)
target_link_libraries(cuphy_hip_bfw_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
add_cuphy_hip_tv_runner(cuphy_hip_bfc bfc cuphy_ex_bfc.cpp WITH_DATASETS)
target_sources(cuphy_hip_bfc PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_bfc PRIVATE cuphy_hip_bfw_host)
add_cuphy_hip_tv_runner(cuphy_hip_srs_bfw srs_bfw
    cuphy_ex_srs_bfw.cpp WITH_DATASETS)
target_sources(cuphy_hip_srs_bfw PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
add_library(cuphy_hip_srs_rx_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/srs_rx.cpp)
target_include_directories(cuphy_hip_srs_rx_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_srs_rx_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_srs_rx_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_srs_rx_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
target_link_libraries(cuphy_hip_srs_bfw PRIVATE
    cuphy_hip_bfw_host cuphy_hip_srs_rx_host)
add_cuphy_hip_tv_runner(cuphy_hip_srs_rx_pipeline srs_rx_pipeline
    cuphy_ex_srs_rx_pipeline.cpp WITH_DATASETS)
target_link_libraries(cuphy_hip_srs_rx_pipeline PRIVATE cuphy_hip_srs_rx_host)

add_library(cuphy_hip_csirs_rx_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/csirs_rx.cpp)
target_include_directories(cuphy_hip_csirs_rx_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_csirs_rx_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_csirs_rx_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_csirs_rx_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
add_cuphy_hip_tv_runner(cuphy_hip_csirs_rx_multi csirs_rx_multi_cell
    cuphy_ex_nzp_csirs_rx_multi_cell.cpp WITH_DATASETS)
target_sources(cuphy_hip_csirs_rx_multi PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_csirs_rx_multi PRIVATE cuphy_hip_csirs_rx_host)

add_library(cuphy_hip_prach_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/prach_rx.cpp)
target_include_directories(cuphy_hip_prach_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_prach_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_prach_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_prach_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components cuphy_hip_core_archive)
add_cuphy_hip_tv_runner(cuphy_hip_prach_multi prach_receiver_multi_cell
    prach_receiver_multi_cell.cpp WITH_DATASETS)
target_sources(cuphy_hip_prach_multi PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_prach_multi PRIVATE cuphy_hip_prach_host)

add_library(cuphy_hip_dl_channel_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/pdcch_tx.cpp
    ${HIP_TREE}/src/cuphy_channels/csirs_tx.cpp
    ${HIP_TREE}/src/cuphy_channels/ssb_tx.cpp)
target_include_directories(cuphy_hip_dl_channel_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_dl_channel_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_dl_channel_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_dl_channel_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)

add_cuphy_hip_tv_runner(cuphy_hip_pdcch pdcch
    embed_pdcch_tf_signal.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_csi_rs csi_rs
    nzp_csi_rs_test.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_ss ss testSS.cpp WITH_DATASETS)
foreach(target IN ITEMS cuphy_hip_pdcch cuphy_hip_csi_rs cuphy_hip_ss)
    target_link_libraries(${target} PRIVATE cuphy_hip_dl_channel_host)
endforeach()
add_cuphy_hip_tv_runner(cuphy_hip_pdsch_dmrs pdsch_dmrs pdsch_dmrs.cpp)

add_library(cuphy_hip_pdsch_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/pdsch_tx.cpp)
target_include_directories(cuphy_hip_pdsch_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_pdsch_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_pdsch_host PRIVATE
    FMT_HEADER_ONLY=1 cudaMemoryTypeUnregistered=hipMemoryTypeUnregistered)
target_link_libraries(cuphy_hip_pdsch_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
add_cuphy_hip_tv_runner(cuphy_hip_pdsch_tx pdsch_tx
    cuphy_ex_pdsch_tx.cpp)
target_link_libraries(cuphy_hip_pdsch_tx PRIVATE
    "-Wl,--start-group" cuphy_hip_pdsch_host cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")
add_cuphy_hip_tv_runner(cuphy_hip_pdsch_multi pdsch_tx_multi_cell
    cuphy_ex_pdsch_tx_multi_cell.cpp)
target_sources(cuphy_hip_pdsch_multi PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_pdsch_multi PRIVATE
    "-Wl,--start-group" cuphy_hip_pdsch_host cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")

add_cuphy_hip_tv_runner(cuphy_hip_cfo_ta_est cfo_ta_est
    cuphy_ex_cfo_ta_est.cpp WITH_DATASETS)
target_link_libraries(cuphy_hip_cfo_ta_est PRIVATE
    "-Wl,--start-group" cuphy_hip_pusch_host cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")

add_cuphy_hip_tv_runner(cuphy_hip_pusch_rx_multi pusch_rx_multi_pipe
    cuphy_ex_pusch_rx_multi_pipe.cpp WITH_DATASETS)
target_sources(cuphy_hip_pusch_rx_multi PRIVATE
    ${HIP_TREE}/examples/pusch_rx_multi_pipe/pusch_rx_test.cpp
    ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_pusch_rx_multi PRIVATE
    "-Wl,--start-group" cuphy_hip_pusch_host cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")

# Alias-style latency runner retained for scripts written during tuning.
add_cuphy_hip_tv_runner(cuphy_hip_pusch_rx_latency pusch_rx_multi_pipe
    cuphy_ex_pusch_rx_multi_pipe.cpp WITH_DATASETS)
target_sources(cuphy_hip_pusch_rx_latency PRIVATE
    ${HIP_TREE}/examples/pusch_rx_multi_pipe/pusch_rx_test.cpp
    ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_pusch_rx_latency PRIVATE
    "-Wl,--start-group" cuphy_hip_pusch_host cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")

# Explicit multistream variant for future multi-pipeline throughput tests.
# On the current one-pipeline runner, gfx936 event/wait costs make it slower
# than the primary-stream executable for every supplied PUSCH vector.
add_cuphy_hip_tv_runner(cuphy_hip_pusch_rx_throughput pusch_rx_multi_pipe
    cuphy_ex_pusch_rx_multi_pipe.cpp WITH_DATASETS)
target_sources(cuphy_hip_pusch_rx_throughput PRIVATE
    ${HIP_TREE}/examples/pusch_rx_multi_pipe/pusch_rx_test.cpp
    ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_pusch_rx_throughput PRIVATE
    "-Wl,--start-group" cuphy_hip_pusch_host_multistream cuphy_hip_tv_host
    cuphy_hip_components cuphy_hip_core_archive "-Wl,--end-group")

add_cuphy_hip_tv_runner(cuphy_hip_srs_ch_est srs_chEst
    cuphy_ex_srs_chEst.cpp WITH_DATASETS)

add_library(cuphy_hip_srs_tx_host STATIC EXCLUDE_FROM_ALL
    ${HIP_TREE}/src/cuphy_channels/srs_tx.cpp)
target_include_directories(cuphy_hip_srs_tx_host PRIVATE
    ${HIP_TREE}/examples/common ${HIP_TREE}/src/cuphy_channels
    ${HIP_TREE}/src/cuphy_hdf5 ${HDF5_INCLUDE_DIRS})
target_compile_options(cuphy_hip_srs_tx_host PRIVATE
    -include${HIP_ROOT}/runtime.hpp -ffunction-sections -fdata-sections)
target_compile_definitions(cuphy_hip_srs_tx_host PRIVATE FMT_HEADER_ONLY=1)
target_link_libraries(cuphy_hip_srs_tx_host PRIVATE
    cuphy_hip_tv_host cuphy_hip_components)
add_cuphy_hip_tv_runner(cuphy_hip_srs_tx srs_tx
    cuphy_ex_srs_tx.cpp WITH_DATASETS)
target_sources(cuphy_hip_srs_tx PRIVATE ${HIP_ROOT}/tv_util_compat.cpp)
target_link_libraries(cuphy_hip_srs_tx PRIVATE cuphy_hip_srs_tx_host)

add_library(cuphy_hip_tv_util STATIC EXCLUDE_FROM_ALL ${HIP_ROOT}/tv_util_compat.cpp)
target_include_directories(cuphy_hip_tv_util PRIVATE ${HIP_TREE}/examples/common)
target_compile_options(cuphy_hip_tv_util PRIVATE -include${HIP_ROOT}/runtime.hpp)
target_link_libraries(cuphy_hip_tv_util PRIVATE cuphy_hip_build)

add_cuphy_hip_tv_runner(cuphy_hip_pdcch_multi pdcch_tx_multi_cell
    cuphy_ex_pdcch_tx_multi_cell.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_csirs_tx_multi csirs_tx_multi_cell
    cuphy_ex_nzp_csirs_tx_multi_cell.cpp WITH_DATASETS)
add_cuphy_hip_tv_runner(cuphy_hip_ssb_multi ssb_tx_multi_cell
    cuphy_ex_ssb_tx_multi_cell.cpp WITH_DATASETS)
foreach(target IN ITEMS cuphy_hip_pdcch_multi cuphy_hip_csirs_tx_multi cuphy_hip_ssb_multi)
    target_link_libraries(${target} PRIVATE
        cuphy_hip_dl_channel_host cuphy_hip_tv_util)
endforeach()

enable_testing()
add_executable(cuphy_hip_validation ${HIP_ROOT}/validation.hip)
target_compile_definitions(cuphy_hip_validation PRIVATE FMT_HEADER_ONLY=1)
target_include_directories(cuphy_hip_validation PRIVATE ${HIP_TREE})
target_link_libraries(cuphy_hip_validation PRIVATE cuphy_hip_components)
add_test(NAME bw100_correctness COMMAND cuphy_hip_validation)
set_tests_properties(bw100_correctness PROPERTIES TIMEOUT 180)
message(STATUS "BW100 component backend: full cuPHY pipelines are not yet validated")

add_executable(cuphy_hip_hdf5_scan EXCLUDE_FROM_ALL ${HIP_ROOT}/hdf5_scan.cpp)
target_include_directories(cuphy_hip_hdf5_scan PRIVATE ${HDF5_INCLUDE_DIRS})
target_link_libraries(cuphy_hip_hdf5_scan PRIVATE ${HDF5_C_LIBRARIES})

# Original component entry points used for comparison with the A100X report.
include(${HIP_ROOT}/benchmark_examples.cmake)
