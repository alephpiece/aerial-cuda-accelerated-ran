/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cuphy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <chrono>
#if defined(__HIP_PLATFORM_AMD__)
#include "soft_demapper_tables.h"
#endif
#include "cuphy.hpp"
#include "cuphy_hdf5.hpp"
#include "hdf5hpp.hpp"

using namespace cuphy;

////////////////////////////////////////////////////////////////////////
// usage()
void usage()
{
    printf("cuphy_ex_sym_demod [options]\n");
    printf("  Options:\n");
    printf("    -h                     Display usage information\n");
    printf("    -k                     Disable warmup (default, preserves original benchmark)\n");
    printf("    -w                     Warm up before timing; report separately from cold API time\n");
    printf("    -c                     Verify deterministic table and clamp boundary inputs\n");
    printf("    -n noise_var           Complex noise variance (default: 1.0)\n");
    printf("    -s num_symbols         Number of symbols to demodulate\n");
    printf("    -q QAM                 QAM (2, 4, 16, 64, or 256) (default: 256)\n");
    printf("    -r num_runs            Number of times to perform batch decoding (default: 1)\n");
}

struct QAM_info
{
    int    num_bits; // number of bits
    double A;        // modulation normalization factor
    double range;    // constellation bounds
    QAM_info(int nb, double A_, double r) : num_bits(nb), A(A_), range(r)
    {}
};

////////////////////////////////////////////////////////////////////////
// get_QAM_info()
// Returns an initialized QAM_info structure, or throws an exception
// (for unsupported QAMs).
QAM_info get_QAM_info(int QAM)
{
    switch(QAM)
    {
    case 2:
        return QAM_info(1, 1 / sqrt(2.0),    2 / sqrt(2.0));
    case 4:
        return QAM_info(2, 1 / sqrt(2.0),    2 / sqrt(2.0));
    case 16:
        return QAM_info(4, 1 / sqrt(10.0),   4 / sqrt(10.0));
    case 64:
        return QAM_info(6, 1 / sqrt(42.0),   8 / sqrt(42.0));
    case 256:
        return QAM_info(8, 1 / sqrt(170.0), 16 / sqrt(170.0));
    default:
        throw std::runtime_error(std::string("Invalid QAM: ") + std::to_string(QAM));
    }
}

////////////////////////////////////////////////////////////////////////
// main()
int main(int argc, char* argv[])
{
    int returnValue = 0;
    cuphyNvlogFmtHelper nvlog_fmt("sym_demod.log");
    try
    {
        //------------------------------------------------------------------
        // Parse command line arguments
        int          iArg = 1;
        std::string  inputFilename;
        bool         useHalf        = false;
        unsigned int numRuns        = 1;
        int          doWarmup       = false;
        bool         boundaryInputs = false;
        int          numSymbols     = 1024;
        int          QAM            = 256;
        float        noiseVar       = 1.0f;
        while(iArg < argc)
        {
            if('-' == argv[iArg][0])
            {
                switch(argv[iArg][1])
                {
                case 'f':
                    useHalf = true;
                    ++iArg;
                    break;
                case 'h':
                    usage();
                    exit(0);
                    break;
                case 'i':
                    if(++iArg >= argc)
                    {
                        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: No input file name specified");
                        exit(1);
                    }
                    inputFilename.assign(argv[iArg++]);
                    break;
                case 'k':
                    doWarmup = false;
                    ++iArg;
                    break;
                case 'w':
                    doWarmup = true;
                    ++iArg;
                    break;
                case 'c':
                    boundaryInputs = true;
                    ++iArg;
                    break;
                case 'n':
                    if((++iArg >= argc) ||
                       (1 != sscanf(argv[iArg], "%f", &noiseVar)))
                    {
                        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Invalid noise variance");
                        exit(1);
                    }
                    ++iArg;
                    break;
                case 'q':
                    if((++iArg >= argc) ||
                       (1 != sscanf(argv[iArg], "%u", &QAM)) ||
                       (QAM < 2)                             ||
                       (QAM > 256))
                    {
                        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Invalid QAM value");
                        exit(1);
                    }
                    ++iArg;
                    break;
                case 'r':
                    if((++iArg >= argc) ||
                       (1 != sscanf(argv[iArg], "%u", &numRuns)) ||
                       (numRuns < 1))
                    {
                        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Invalid number of runs: {}", argv[iArg]);
                        exit(1);
                    }
                    ++iArg;
                    break;
                case 's':
                    if((++iArg >= argc) ||
                       (1 != sscanf(argv[iArg], "%i", &numSymbols)) ||
                       (numSymbols < 1))
                    {
                        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Invalid number of symbols: {}", argv[iArg]);
                        exit(1);
                    }
                    ++iArg;
                    break;
                default:
                    NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Unknown option: {}", argv[iArg]);
                    usage();
                    exit(1);
                    break;
                }
            }
            else
            {
                NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "ERROR: Invalid command line argument: {}", argv[iArg]);
                exit(1);
            }
        }
        QAM_info qInfo = get_QAM_info(QAM);
        printf("*********************************************************************\n");
        printf("Symbol demodulation configuration:\n");
        printf("*********************************************************************\n");
        //printf("HDF5 input file     = %s\n", inputFilename.c_str());
        printf("Number of symbols     = %i\n", numSymbols);
        printf("Number of runs        = %i\n", numRuns);
        printf("QAM                   = %i\n", QAM);
        printf("num_bits              = %i\n", qInfo.num_bits);
        printf("A                     = %f (1 / %.0f)\n", qInfo.A, (1 / (qInfo.A * qInfo.A)));
        printf("range                 = %f (%.0f A)\n", qInfo.range, round(qInfo.range / qInfo.A));
        printf("Data type             = %s\n", useHalf ? "fp16" : "fp32");
        printf("Noise variance        = %f\n", noiseVar);

        //--------------------------------------------------------------
        // Allocate device tensors
        tensor_device tSym(useHalf ? CUPHY_C_16F : CUPHY_C_32F,
                           {numSymbols});
        tensor_device tLLR(useHalf ? CUPHY_R_16F : CUPHY_R_32F,
                           {numSymbols * qInfo.num_bits});
        //--------------------------------------------------------------
        // Initialize random data
        typed_tensor<CUPHY_C_32F, pinned_alloc> symbols(numSymbols);
        std::mt19937                            e2;
        std::uniform_real_distribution<>        dist(-qInfo.range, qInfo.range);
        for(size_t i = 0; i < numSymbols; ++i)
        {
            symbols(i) = make_cuFloatComplex(dist(e2), dist(e2));
            //printf("%lu: (%f, %f)\n", i, symbols(i).x, symbols(i).y);
        }
        if(boundaryInputs)
        {
            const int width = QAM == 256 ? 32 : QAM == 64 ? 16 : QAM == 16 ? 8 : 4;
            const double fractions[] = {0.0, 0.25, 0.5, 0.75, -0.001, 0.001};
            for(size_t i = 0; i < numSymbols; ++i)
            {
                const double p = double(i % (width + 8)) - 4 + fractions[(i / (width + 8)) % 6];
                symbols(i) = make_cuFloatComplex(float((2 * p - width) * qInfo.A),
                                                float((width - 2 * p) * qInfo.A));
            }
        }
        //--------------------------------------------------------------
        // Copy to device tensor
        tSym.copy(symbols);
        //--------------------------------------------------------------
        // Initialize a cuPHY context
        const auto contextBegin = std::chrono::steady_clock::now();
        cuphy::context ctx;
        const auto contextEnd = std::chrono::steady_clock::now();
        printf("Context initialization CPU usec = %.3f\n",
               std::chrono::duration<double, std::micro>(contextEnd - contextBegin).count());
        printf("Timing mode = %s\n", doWarmup ? "warmed API" : "first API after context initialization");
        if(doWarmup)
        {
            ctx.demodulate_symbol(tLLR, tSym, qInfo.num_bits, noiseVar);
            cudaDeviceSynchronize();
        }
        //--------------------------------------------------------------
        // Execute the API call in a timed loop
        cuphy::event_timer tmr;

        tmr.record_begin();
        for(unsigned int uRun = 0; uRun < numRuns; ++uRun)
        {
            ctx.demodulate_symbol(tLLR, tSym, qInfo.num_bits, noiseVar);
        }
        tmr.record_end();
        tmr.synchronize();
        //--------------------------------------------------------------
        // Copy output to host
        typed_tensor<CUPHY_R_32F, pinned_alloc> LLR_h(numSymbols * qInfo.num_bits);
        
        LLR_h.copy(tLLR);
        cudaStreamSynchronize(0); // Synchronize async copy to pinned mem

#if defined(__HIP_PLATFORM_AMD__)
        // Check actual API output after the timed interval. Use the original
        // binary16 table values and the documented CUDA texture coordinates;
        // this detects the gfx936 texture library's previous all-zero result.
        const auto half_value = [](uint16_t bits) {
            const int e = (bits >> 10) & 31;
            const float mag = std::ldexp(float((bits & 1023) + (e ? 1024 : 0)),
                                         e ? e - 25 : -24);
            return (bits & 0x8000) ? -mag : mag;
        };
        const uint16_t* table = QAM == 256 ? QAM_256_table :
                                QAM == 64 ? QAM_64_table : QAM_16_table;
        const int width = QAM == 256 ? 32 : QAM == 64 ? 16 : 8;
        const float m = float(1.0 / (2 * width * qInfo.A));
        const float b = 0.5f + 0.5f / width;
        float maxError = 0.0f;
        size_t mismatches = 0, nonzero = 0;
        for(int s = 0; s < numSymbols; ++s)
        {
            float v[2] = {symbols(s).x, symbols(s).y};
            if(useHalf)
                for(float& x : v) x = __half2float(__float2half_rn(x));
            for(int bit = 0; bit < qInfo.num_bits; ++bit)
            {
                float ref;
                if(QAM == 2) ref = float((v[0] + v[1]) * (4.0f / noiseVar) / sqrt(2.0));
                else if(QAM == 4) ref = float(v[bit] * (4.0f / noiseVar) / sqrt(2.0));
                else
                {
                    float u;
                    if(useHalf)
                    {
                        const uint16_t mBits = QAM == 256 ? 0x3285 : QAM == 64 ? 0x327b : 0x3253;
                        const uint16_t bBits = QAM == 256 ? 0x3820 : QAM == 64 ? 0x3840 : 0x3880;
                        u = __half2float(__float2half_rn(std::fma(half_value(mBits),
                                                v[bit & 1], half_value(bBits))));
                    }
                    else u = std::fma(m, v[bit & 1], b);
                    const float pos = std::clamp(u * width - 0.5f, 0.0f, float(width - 1));
                    const int left = int(pos), right = std::min(left + 1, width - 1);
                    const float w = std::nearbyint((pos - left) * 256.0f) / 256.0f;
                    const float lo = half_value(table[4 * left + bit / 2]);
                    const float hi = half_value(table[4 * right + bit / 2]);
                    ref = (1 - w) * lo + w * hi;
                    if(useHalf) ref = __half2float(__float2half_rn(ref));
                    float scale = 2.0f * (1.0f / noiseVar);
                    if(useHalf) scale = __half2float(__float2half_rn(scale));
                    ref *= scale;
                    if(useHalf) ref = __half2float(__float2half_rn(ref));
                }
                const float actual = LLR_h(s * qInfo.num_bits + bit);
                const float err = std::fabs(actual - ref);
                maxError = std::max(maxError, err);
                nonzero += actual != 0.0f;
                const float tol = useHalf ? 0.002f * std::max(1.0f, std::fabs(ref)) :
                                            2.0e-6f * std::max(1.0f, std::fabs(ref));
                mismatches += !std::isfinite(actual) || err > tol;
            }
        }
        printf("LLR reference comparison: %s; mismatches=%zu/%i max_abs_error=%.9g nonzero=%zu\n",
               mismatches ? "FAIL" : "PASS", mismatches, numSymbols * qInfo.num_bits,
               maxError, nonzero);
        if(mismatches) returnValue = 1;
#endif

        //for(int i = 0; i < (numSymbols * qInfo.num_bits); ++i)
        //{
        //    printf("%i: %f\n", i, LLR_h(i));
        //}

        float avg_time_sec = tmr.elapsed_time_ms() / ((1000.0f) * numRuns);
        printf("Average (%u runs) elapsed time in usec = %.1f, throughput = %.2f \n",
               numRuns,
               tmr.elapsed_time_ms() * 1000 / numRuns,
               0 / avg_time_sec);
    }

    catch(std::exception& e)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "EXCEPTION: {}", e.what());
        returnValue = 1;
    }
    catch(...)
    {
        NVLOGE_FMT(NVLOG_PUSCH, AERIAL_CUPHY_EVENT,  "UNKNOWN EXCEPTION");
        returnValue = 2;
    }
    return returnValue;
}
