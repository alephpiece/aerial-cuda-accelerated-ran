# cuPHY on Hygon BW100

This backend targets the eight installed BW100 devices (`gfx936`, Wave64) with
DTK 25.10. It generates HIP sources in the build directory, so the upstream
CUDA build remains available. The source generator handles API spelling; the
project-owned compatibility code and conditional source changes handle warp,
half, complex, graph, pipeline, FFT, and LDPC semantics.

```sh
cmake -S cuPHY -B build_bw100 -G Ninja -DCUPHY_USE_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build_bw100 -j8
./build_bw100/cuphy_hip_validation --quick
./build_bw100/cuphy_hip_validation
./build_bw100/cuphy_hip_validation --bench
python3 cuPHY/hip/audit_compile.py --build build_bw100 --scope core --jobs 8
cmake --build build_bw100 --target cuphy_hip_core_objects -j2
cmake --build build_bw100 --target cuphy_hip_core_archive -j2
cmake --build build_bw100 --target cuphy_hip_pucch_rx_pipeline -j2
```

The build creates `hip_source/` and the FFT table under `LUTS/` automatically.
Use `cmake --build build_bw100 --target cuphy_hip_sources` to refresh these
files without compiling. Ninja tracks the generator scripts, hipify table and
original source files. A reconfigured source list removes retired files from
the mirror. The syntax audit may still inspect translated files outside the
production archive.

The default build produces `libcuphy_hip_components.a` and
`cuphy_hip_validation`. The separate `cuphy_hip_core_objects` target generates
gfx936 device code for the production CUDA translation units; the
`cuphy_hip_core_archive` target packages those objects into a static library.
Runnable targets cover PUCCH, PUSCH, PDSCH, PRACH, SRS, BFC, PDCCH, SSB,
CSI-RS, and the component examples used by `examplesTotal_TV`. The syntax audit excludes historical
`attic` implementations, NVIDIA cubin wrappers, and `ldpc2_global.cu`, which
is absent from upstream's product CMake source list and references commented
implementations. `--scope all` inventories those files too, but its failures
are expected until historical NVIDIA-specific code is migrated or retired.

The validation executable checks logical 32-lane CUDA groups within Wave64,
packed 16-bit atomics, block FFTs (256/1024 points against a CPU DFT), tensor
operations, BPSK through 256-QAM, RNG properties, and LDPC encoder output.
The LDPC test checks every parity equation of both base graphs for all 51
lifting factors, with punctured and unpunctured cases. The quick test uses 24
configurations; the full test uses 408. Both also check adaptive 256-, 512-,
and 1024-thread launches at Z=2/288/384.

Encoder measurements on BW100 device 0 swept both base graphs, eight lifting
factors (Z=2,4,8,52,128,256,352,384), five batch sizes (1,4,64,128,256),
and four CTA sizes (128,256,512,1024). Boundary checks also measured
Z=224,240,288,320. The selected CTA is 256 threads for Z=2 with at least
256 code blocks; 1024 threads for Z>=288 with fewer than 256 code blocks;
512 threads otherwise. For BG1 Z=2 at 128 code blocks, 512 threads took
14.79 us versus 26.72 us with 1024. At 256 code blocks, 256 threads took
18.44 us versus 26.05 us with 512. For BG1 Z=384 at 256 code blocks,
512 threads delivered about 89 Gbps of information throughput versus about
66 Gbps with 1024. These timings are for the measured workloads and device;
other workloads and pipeline-level performance require separate tuning.

The N=1024 in-block inverse FFT benchmark with 128 transforms took about
28.8 us per batch (4.44 million transforms/s) on device 0. This FFT is
correct against a CPU DFT for N=256/1024, but large transforms still need
a tuned device FFT implementation.

The standalone PUCCH TV runner follows the upstream quickstart command line:

```sh
./build_bw100/cuphy_hip_pucch_rx_pipeline -i <PUCCH_F*_gNB_CUPHY_*.h5> -r 1 -m 0
./build_bw100/cuphy_hip_pucch_rx_pipeline -i <PUCCH_F*_gNB_CUPHY_*.h5> -r 1 -m 1
```

All 35 supplied PUCCH F0/F1/F2/F3 HDF5 vectors pass with zero reference
mismatches. The five PUSCH RX vectors pass payload and CRC checks in both
streams and HIP Graph modes, including LDPC lifting factors from Z=8 through
Z=128. The PDSCH, PRACH, SRS, BFC, PDCCH, SSB, and CSI-RS runners also pass
their supplied single- and multi-cell vectors.

See [TV_TEST_REPORT.md](TV_TEST_REPORT.md) for the complete coverage table,
performance observations, log locations, and the distinction between runtime
numerical validation and structural HDF5 coverage.

中文交付报告见
[BW100_ADAPTATION_TEST_REPORT_ZH.md](BW100_ADAPTATION_TEST_REPORT_ZH.md)，
逐文件算法验证清单见
[BW100_VALIDATED_HDF5_MANIFEST.txt](BW100_VALIDATED_HDF5_MANIFEST.txt)。
