# Welcome to the top-level repo of Accel-Sim and AccelWattch
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/accel-sim/accel-sim-framework)  
[![CI Runs](https://github.com/accel-sim/accel-sim-framework/actions/workflows/main.yml/badge.svg?branch=dev&event=push)](https://github.com/accel-sim/accel-sim-framework/actions/workflows/main.yml)
[![Weekly Tests](https://github.com/accel-sim/accel-sim-framework/actions/workflows/weekly.yml/badge.svg)](https://github.com/accel-sim/accel-sim-framework/actions/workflows/weekly.yml)
- [Welcome to the top-level repo of Accel-Sim and AccelWattch](#welcome-to-the-top-level-repo-of-accel-sim-and-accelwattch)
  - [Dependencies](#dependencies)
  - [Overview](#overview)
  - [Accel-Sim Components](#accel-sim-components)
    - [Accel-Sim Tracer](#accel-sim-tracer)
      - [A simple example](#a-simple-example)
      - [Spinlock handling](#spinlock-handling)
      - [Pre-traced applications](#pre-traced-applications)
    - [Accel-Sim SASS Frontend and Simulation Engine](#accel-sim-sass-frontend-and-simulation-engine)
    - [GPU TLB (Translation Lookaside Buffer)](#gpu-tlb-translation-lookaside-buffer)
    - [Accel-Sim Correlator](#accel-sim-correlator)
    - [Accel-Sim Tuner](#accel-sim-tuner)
    - [How do I quickly just run what GitHub action runs?](#how-do-i-quickly-just-run-what-github-action-runs)
  - [AccelWattch Overview](#accelwattch-overview)


The [ISCA 2020 paper](https://conferences.computer.org/isca/pdfs/ISCA2020-4QlDegUf3fKiwUXfV0KdCm/466100a473/466100a473.pdf)
describes the goals of Accel-Sim and introduces the tool. This readme is meant to provide tutorial-like details on how to use the Accel-Sim
framework. If you use any component of Accel-Sim, please cite:

```
Mahmoud Khairy, Zhensheng Shen, Tor M. Aamodt, Timothy G. Rogers,
Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling,
in 2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)
```

This repository also includes AccelWattch: A Power Modeling Framework for Modern GPUs. The [MICRO 2021 paper](http://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf) introduces AccelWattch. Please look at our [AccelWattch MICRO'21 Artifact Manual](https://github.com/accel-sim/accel-sim-framework/blob/release/AccelWattch.md) for detailed information on various AccelWattch components. For information on just running AccelWattch, please look at the [AccelWattch Overview](https://github.com/accel-sim/accel-sim-framework/blob/release/README.md#accelwattch-overview) section in this read-me.
If you use any component of AccelWattch, please cite:

```
Vijay Kandiah, Scott Peverelle, Mahmoud Khairy, Amogh Manjunath, Junrui Pan, Timothy G. Rogers, Tor Aamodt, Nikos Hardavellas,
AccelWattch: A Power Modeling Framework for Modern GPUs,
in 2021 IEEE/ACM International Symposium on Microarchitecture (MICRO)
```


## Dependencies

This package is meant to be run on a modern linux distro.
A docker image that works with this repo can be found [here](https://github.com/accel-sim/Dockerfile/pkgs/container/accel-sim-framework).
The dockerfile used to build this image can be found [here](https://github.com/accel-sim/Dockerfile), which built on top of `nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04`.

To build on local machine, install the following packages with CUDA toolkit:
```bash
# Assuming running on Ubuntu 24.04 and installing CUDA 12.8
sudo apt-get install  -y wget build-essential xutils-dev bison zlib1g-dev flex \
      libglu1-mesa-dev git g++ libssl-dev libxml2-dev libboost-all-dev git g++ \
      libxml2-dev vim python-setuptools build-essential python3-pip

pip3 install pyyaml plotly psutil
wget https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run
sh cuda_12.8.1_570.124.06_linux.run --silent --toolkit
rm cuda_12.8.1_570.124.06_linux.run
```

## Overview

The code for the Accel-Sim and AccelWattch frameworks are in this repo. Accel-Sim 1.0 uses the
[GPGPU-Sim 4.0](https://github.com/accel-sim/accel-sim-framework/blob/dev/gpu-simulator/gpgpu-sim4.md) performance model, which was released as part of the original
Accel-Sim paper. Building the trace-based Accel-Sim will pull the right version of
GPGPU-Sim 4.0 and the AccelWattch power model to use in Accel-Sim. AccelWattch replaces the GPUWattch power model in GPGPU-Sim 4.0.

There is an additional repo where we have collected a set of common GPU applications and a common infrastructure for building
them with different versions of CUDA. If you use/extend this app framework, it makes Accel-Sim easily usable
with a few simple command lines. The instructions in this README will take you through how to use Accel-Sim with
the apps in from this collection as well as just on your own, with your own apps.

[GPU App Collection](https://github.com/accel-sim/gpu-app-collection)

AccelWattch microbenchmarks and AccelWattch validation set benchmarks are also included. For more information on these benchmarks, please look at our [MICRO 2021 paper](http://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf) and [AccelWattch MICRO'21 Artifact Manual](https://github.com/accel-sim/accel-sim-framework/blob/release/AccelWattch.md).

## Accel-Sim Components

![Accel-Sim Overview](https://accel-sim.github.io/assets/img/accel-sim-crop.svg)

> Note, that all the python scripts in the following sections have more detailed options explanations when run with `--help`

### Accel-Sim Tracer

An NVBit tool for generating SASS traces from CUDA applications. Code for the tool lives in `./util/tracer_nvbit/`. To make the tool:

```bash
export CUDA_INSTALL_PATH=<your_cuda>
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
./util/tracer_nvbit/install_nvbit.sh
make -C ./util/tracer_nvbit/
```
#### A simple example

The following example demonstrates how to trace the simple rodinia functional tests
that get run in our travis regressions:

```bash
# Make sure CUDA_INSTALL_PATH is set, and PATH includes nvcc
# Get the applications, their data files and build them:
git clone https://github.com/accel-sim/gpu-app-collection
source ./gpu-app-collection/src/setup_environment
make -j -C ./gpu-app-collection/src rodinia_2.0-ft
make -C ./gpu-app-collection/src data

# Run the applications with the tracer (remember you need a real GPU for this):
./util/tracer_nvbit/run_hw_trace.py -B rodinia_2.0-ft -D <gpu-device-num-to-run-on>
```

That's it. The traces for the short-running rodinia tests will be generated in:
```bash
./hw_run/traces/
```

To extend the tracer, use other apps and understand what, exactly is going on, read [this](https://github.com/accel-sim/accel-sim-framework/blob/dev/util/tracer_nvbit/README.md).

#### Spinlock handling

If your application contains spinlock instructions, you can handle them with the tracer by using the following command:

```bash
./util/tracer_nvbit/run_hw_trace.py -B rodinia_2.0-ft -D <gpu-device-num-to-run-on> --spinlock_handling fast_forward
```

This will fast forward the spinlock instructions and keep the spinlock instructions for the number of iterations specified in the `--spinlock_fast_forward_iterations` arg option.

The tool for spinlock detection is in `./util/tracer_nvbit/others/spinlock_tool/`.

#### Pre-traced applications
For convience, we have included a repository of pre-traced applications - to get all those traces, simply run:
```bash
./get-accel-sim-traces.py
```
and follow the instructions.

### Accel-Sim SASS Frontend and Simulation Engine

A simulator frontend that consumes SASS traces and feeds them into a performance model. The intial release of Accel-Sim coincides with the release of [GPGPU-Sim 4.0](https://github.com/accel-sim/accel-sim-framework/blob/dev/gpu-simulator/gpgpu-sim4.md), which acts as the detailed performance model. To build the Accel-Sim simulator that uses the traces, do the following:

**Option 1: Build GPGPU-Sim directly (recommended for development):**

```bash
# Navigate to GPGPU-Sim directory
cd gpu-simulator/gpgpu-sim

# Set required environment variables
export GPGPUSIM_ROOT=$(pwd)
export CUDA_INSTALL_PATH=/usr/local/cuda
export GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1

# Build GPGPU-Sim
make -j8
```

**Option 2: Build full Accel-Sim with setup script:**

```bash
# Install Python dependencies
pip3 install -r requirements.txt

# Source environment setup (sets GPGPUSIM_ROOT, CUDA_INSTALL_PATH, etc.)
source ./gpu-simulator/setup_environment.sh

# Build with make
make -j8 -C ./gpu-simulator/

# Alternative: Build with CMake
# cmake -S ./gpu-simulator/ -B ./gpu-simulator/build
# cmake --build ./gpu-simulator/build -j8
# cmake --install ./gpu-simulator/build
```

This will produce an executable in:
```bash
./gpu-simulator/bin/release/accel-sim.out
```

**Note:** Option 1 builds only GPGPU-Sim (the performance model), while Option 2 builds the full Accel-Sim stack including the trace-driven frontend. For TLB development and testing, Option 1 is sufficient.

Running the [simple example](#a-simple-example) in the [tracer section](#accel-sim-tracer):

```bash
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -C QV100-SASS -T ./hw_run/traces/device-<device-num>/<cuda-version>/ -N myTest
```

The above command will run the workloads in Accel-Sim's SASS traces-driven mode. You can also run the workloads in PTX mode using:

```txt
PTX mode usage: ./util/job_launching/run_simulations.py -B <benchmark> -C <gpu_config> -N <run_identifier>
Optional:
[-B benchmark]              (From the gpu-app-collection compiled in Step 1)
[-C gpu_config]             (List of supported configs: accel-sim-framework/util/job_launching/configs/define-standard-cfgs.yml)
```
Eg:
```bash
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -C QV100-PTX -N myTest-PTX
```


You can monitor the tests using:
```bash
./util/job_launching/monitor_func_test.py -v -N myTest
```
After the jobs finish - you can collect all the stats using:
```bash
./util/job_launching/get_stats.py -N myTest | tee stats.csv
```

If you want to run the accel-sim.out executable command itself for specific workload, you can use:
```bash
/gpu-simulator/bin/release/accel-sim.out -trace ./hw_run/rodinia_2.0-ft/9.1/backprop-rodinia-2.0-ft/4096___data_result_4096_txt/traces/kernelslist.g -config ./gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config -config ./gpu-simulator/configs/tested-cfgs/SM7_QV100/trace.config
```
However, we encourage you to use our workload launch manager 'run_simulations' script as shown above, which will greatly simplify the simulation process and increase productivity.

To understand what is going on and how to just run the simulator in isolation without the framework, read [this](https://github.com/accel-sim/accel-sim-framework/tree/dev/util/job_launching/README.md).

To better undersatnd the Accel-Sim front-end and the interface with GPGPU-Sim, read [this](https://github.com/accel-sim/accel-sim-framework/blob/dev/gpu-simulator/README.md).

### GPU TLB (Translation Lookaside Buffer)

Accel-Sim includes a complete multi-level TLB implementation for modeling virtual-to-physical address translation in GPU memory systems. The TLB hierarchy includes both L1 Data TLB (per-core private) and L2 TLB (unified, shared across cores), providing realistic performance modeling with configurable parameters, detailed statistics collection, and integration with the AccelWattch power model.

#### Features

- **Multi-Level TLB Hierarchy**: L1 DTLB (per-core private) and unified L2 TLB (shared across all cores)
- **Per-Core Private L1 TLBs**: Each shader core has its own dedicated L1 Data TLB
- **Shared Unified L2 TLB**: Optional larger, slower TLB shared by all cores (currently serves L1 DTLBs; extensible to ITLBs)
- **Configurable Parameters**: TLB size, page size, lookup latency, and miss penalty for both levels
- **LRU Replacement Policy**: Realistic eviction of TLB entries when full
- **Page Walk Simulation**: Configurable latency for handling TLB misses
- **Comprehensive Statistics**: Hit rate, miss rate, L2 hit rate, stall cycles per kernel
- **Power Modeling**: Integrated with AccelWattch for TLB power estimation
- **Backward Compatible**: TLB can be disabled for baseline comparisons

#### TLB Configuration

Add the following options to your `gpgpusim.config` file:

**L1 Data TLB (Per-Core):**
```bash
-gpgpu_dtlb_config <entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>
```

**L2 TLB (Shared, Optional):**
```bash
-gpgpu_l2tlb_config <entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>
```

**Multi-Level Page Walk (x86-64 4-Level, Optional):**
```bash
-gpgpu_page_walk_config <num_levels>:<L0_latency>:<L1_latency>:<L2_latency>:<L3_latency>:<pwc_enabled>:<pwc_size>
```

**Parameters:**
- `entries`: Number of TLB entries (e.g., 32, 64, 128, 256 for L1; 512, 1024, 2048 for L2)
- `page_size_KB`: Page size in kilobytes (typically 4, 64, or 2048)
- `lookup_latency`: TLB lookup latency in cycles (typically 1-3 for L1, 3-10 for L2)
- `miss_penalty`: Page table walk latency in cycles (typically 50-150) - **only used if multi-level page walk is disabled**
- `num_levels`: Number of page table levels (typically 4 for x86-64)
- `L0_latency`, `L1_latency`, `L2_latency`, `L3_latency`: Latency for each page table level (PML4, PDPT, PD, PT)
- `pwc_enabled`: Enable Page Walk Cache (0=disabled, 1=enabled)
- `pwc_size`: Number of Page Walk Cache entries (typically 32-128)

**Example Configurations:**

```bash
# High-end GPU (Volta V100) with L2 TLB and realistic page walk
-gpgpu_dtlb_config 128:4:1:80
-gpgpu_l2tlb_config 1024:4:5:80
-gpgpu_page_walk_config 4:20:20:20:20:1:32

# Mid-range GPU (Turing RTX 2060) with L2 TLB and realistic page walk
-gpgpu_dtlb_config 64:4:2:100
-gpgpu_l2tlb_config 512:4:6:100
-gpgpu_page_walk_config 4:25:25:25:25:1:32

# L1 TLB only with simple page walk (no L2, no multi-level)
-gpgpu_dtlb_config 128:4:1:80
-gpgpu_l2tlb_config none
-gpgpu_page_walk_config none

# Realistic page walk without Page Walk Cache
-gpgpu_dtlb_config 128:4:1:80
-gpgpu_l2tlb_config 1024:4:5:80
-gpgpu_page_walk_config 4:20:20:20:20:0:0

# Disable all TLBs (baseline comparison)
-gpgpu_dtlb_config none
-gpgpu_l2tlb_config none
-gpgpu_page_walk_config none
```

**Recommended Settings by Architecture:**

| Architecture | L1 Configuration | L2 Configuration | Page Walk Configuration | Description |
|--------------|------------------|------------------|------------------------|-------------|
| Volta (V100) | `128:4:1:80` | `1024:4:5:80` | `4:20:20:20:20:1:32` | 128 L1 entries/core, 1024 L2 shared, x86-64 4-level PW |
| Turing (RTX) | `64:4:2:100` | `512:4:6:100` | `4:25:25:25:25:1:32` | 64 L1 entries/core, 512 L2 shared, x86-64 4-level PW |
| Ampere (A100) | `256:4:1:60` | `2048:4:4:60` | `4:15:15:15:15:1:64` | 256 L1 entries/core, 2048 L2 shared, x86-64 4-level PW |

#### Multi-Level Page Walk

The simulator now supports realistic x86-64 4-level page table walks, replacing the simplified single-latency page walk model:

**Page Table Hierarchy (x86-64):**
- **Level 0 (PML4)**: Page Map Level 4 - Top-level page table
- **Level 1 (PDPT)**: Page Directory Pointer Table
- **Level 2 (PD)**: Page Directory
- **Level 3 (PT)**: Page Table - Final level containing page frame numbers

**Page Walk Cache (PWC):**
- Caches intermediate page table entries to accelerate repeated page walks
- Reduces the number of page table levels that need to be accessed on subsequent misses to the same region
- Configurable size (typically 32-128 entries)
- Uses LRU replacement policy

**When to Use Multi-Level Page Walk:**
- For realistic memory system modeling with accurate page walk latencies
- When studying the impact of page table walks on GPU performance
- For workloads with large working sets that cause frequent TLB misses
- To evaluate the benefit of Page Walk Caches

**Note:** When multi-level page walk is enabled, the `miss_penalty` parameter in TLB configuration is ignored. The total page walk latency is calculated as the sum of latencies for all levels that need to be accessed (accounting for PWC hits).

**Page Walk Flow:**

```
TLB Miss → Check L2 TLB → L2 Miss → Initiate Multi-Level Page Walk

Example Page Walk with PWC:
  Level 0 (PML4): Check PWC → PWC miss → Access PT (20 cycles)
  Level 1 (PDPT): Check PWC → PWC hit  → Skip (0 cycles)
  Level 2 (PD):   (skipped due to PWC hit)
  Level 3 (PT):   Check PWC → PWC miss → Access PT (20 cycles)

Total latency: 40 cycles (vs 80 cycles for full walk without PWC)
```

**PWC Behavior:**

The Page Walk Cache accelerates page walks by caching intermediate page table entries:

1. **On TLB Miss**: Start page walk at Level 0 (PML4)
2. **For Each Level**:
   - Check if this level's entry is in PWC
   - **PWC Hit**: Skip to next level with reduced latency
   - **PWC Miss**: Access page table level, add latency
3. **On Completion**: Fill PWC with accessed levels

**Performance Impact:**

The multi-level page walk more accurately models real hardware behavior:

- **Without PWC**: 4 levels × 20 cycles = 80 cycles per page walk
- **With PWC (20% hit rate)**: Average ~64 cycles per page walk
- **Accuracy**: Matches real x86-64 page walk behavior

**Future Enhancements:**

Potential improvements for future development:
1. Support for huge pages (2MB, 1GB)
2. Page table level caching in L1/L2 data cache
3. Speculative page walks
4. TLB prefetching
5. Variable latencies per level based on memory hierarchy
6. Support for other page table formats (ARM, RISC-V)

**Implementation Details:**

Modified files for multi-level page walk support:
- **gpu-tlb.h**: Added `page_walk_config` class, `pwc_entry` structure, enhanced `page_walk_tracker`
- **gpu-tlb.cc**: Implemented multi-level walk logic, PWC lookup/fill, statistics tracking
- **shader.h/cc**: Added page walk configuration and initialization
- **gpu-sim.cc**: Registered configuration option, set up L2 TLB page walk config
- **trace_driven.cc**: Set up page walk config for trace-driven mode
- **gpgpusim.config**: Default page walk configuration

**Backward Compatibility:**

- When `page_walk_config` is set to `none`, the system uses the legacy single-latency page walk
- The `miss_penalty` parameter in TLB config is used only when multi-level page walk is disabled
- Existing configurations without `-gpgpu_page_walk_config` continue to work unchanged

#### TLB Statistics Output

After each kernel execution, the simulator prints TLB statistics:

```
============= L1 Data TLB Statistics (Core 0) =============
Total Accesses:  590901
Total Hits:      242993
Total Misses:    347908
L2 Hits:         312155  (89.7% of L1 misses served by L2)
Hit Rate:        0.4112 (41.12%)
Miss Rate:       0.5888 (58.88%)
L2 Hit Rate:     0.8972 (89.72%) [of L1 misses]

--- Multi-Level Page Walk Statistics ---
Page Table Levels: 4
Level Latencies:   [20, 20, 20, 20] cycles
Total PW Latency:  80 cycles

Page Table Level Accesses:
  Level 0 (PML4): 35753
  Level 1 (PDPT): 35753
  Level 2 (PD):   28602
  Level 3 (PT):   28602

Page Walk Cache (PWC) Statistics:
  PWC Size:   32 entries
  PWC Hits:   7151
  PWC Misses: 28602
  PWC Hit Rate: 0.2000 (20.00%)

Occupancy: 128 / 128 (100.00%)
===========================================================
```

**Statistics Descriptions:**

| Statistic | Description |
|-----------|-------------|
| `Total Accesses` | Total number of TLB lookups performed |
| `Total Hits` | Number of successful TLB translations (no page walk) |
| `Total Misses` | Number of L1 TLB misses (may be served by L2 or page walk) |
| `L2 Hits` | Number of L1 misses served by L2 TLB (avoiding page walk) |
| `Hit Rate` | Ratio of hits to total accesses (higher is better) |
| `Miss Rate` | Ratio of misses to total accesses (lower is better) |
| `L2 Hit Rate` | Percentage of L1 misses served by L2 (higher = fewer page walks) |
| `Page Table Levels` | Number of levels in the page table hierarchy |
| `Level Latencies` | Latency in cycles for each page table level access |
| `Total PW Latency` | Total latency for a full page walk (sum of all levels) |
| `Level X Accesses` | Number of accesses to each page table level |
| `PWC Size` | Number of entries in the Page Walk Cache |
| `PWC Hits` | Page Walk Cache hits (skipped page table levels) |
| `PWC Misses` | Page Walk Cache misses (full level access required) |
| `PWC Hit Rate` | Effectiveness of Page Walk Cache in reducing PT accesses |
| `Occupancy` | Number of valid TLB entries / Total TLB capacity |

**Expected TLB Hit Rates:**

| Workload Type | Typical Hit Rate | Notes |
|---------------|------------------|-------|
| Regular memory access | 95-99% | Sequential or strided access patterns |
| Irregular memory access | 70-90% | Random or scattered access patterns |
| Large working set | 60-80% | Working set exceeds TLB capacity |
| Small working set | >99% | Working set fits in TLB |

**Performance Impact:**

Expected performance impact when enabling TLB (compared to perfect TLB):
- **Well-behaved workloads**: <2% IPC degradation
- **Average workloads**: 2-5% IPC degradation
- **TLB-sensitive workloads**: 5-15% IPC degradation

#### Implementation Details

**Multi-Level TLB Architecture:**

```
┌─────────────────────────────────────────┐
│         Shader Core 0 (SM)              │
│  ┌────────────┐      ┌──────────────┐  │
│  │ Load/Store │─────>│  L1 Data TLB │  │
│  │    Unit    │      │  (128 entries)│  │
│  └────────────┘      └──────┬───────┘  │
│                             │ (miss)   │
└─────────────────────────────┼──────────┘
                              │
┌─────────────────────────────┼──────────┐
│         Shader Core 1 (SM)  │          │
│  ┌────────────┐      ┌──────┴───────┐  │
│  │ Load/Store │─────>│  L1 Data TLB │  │
│  │    Unit    │      │  (128 entries)│  │
│  └────────────┘      └──────┬───────┘  │
│                             │ (miss)   │
└─────────────────────────────┼──────────┘
                              │
        ┌─────────────────────▼──────────────────────┐
        │         Shared L2 TLB (1024 entries)       │
        └─────────────────────┬──────────────────────┘
                              │ (miss)
                     ┌────────▼────────┐
                     │   Page Walk     │
                     │  (80-150 cycles)│
                     └─────────────────┘
```

**Multi-Level TLB Access Flow:**

1. **Memory Instruction Issue**: Load/store instruction enters memory pipeline
2. **L1 TLB Lookup**: Virtual address is checked against L1 TLB entries
3. **L1 Hit Path**: If VPN found in L1 TLB, physical address is immediately available
4. **L1 Miss Path**: If VPN not found in L1:
   - Check shared L2 TLB (if configured)
   - **L2 Hit**: Fill L1 TLB from L2 (no page walk needed)
   - **L2 Miss**: Initiate page table walk with configurable latency
5. **Page Walk** (L1 and L2 miss):
   - Stall memory request until translation completes
   - Fill both L2 and L1 TLB entry (evict LRU if necessary)
   - Resume memory request with translated address
6. **Cache Access**: Physical address proceeds to L1D cache

#### Building and Running with TLB Support

##### 1. Initial Build

**First-time build or building from clean state:**

```bash
# Navigate to GPGPU-Sim directory
cd gpu-simulator/gpgpu-sim

# Set required environment variables
export GPGPUSIM_ROOT=$(pwd)
export CUDA_INSTALL_PATH=/usr/local/cuda
export GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1

# Build GPGPU-Sim library
make -j8

# Build Accel-Sim binary
cd ..
source ./setup_environment.sh
make -j8

# Set library path for running
export LD_LIBRARY_PATH=$(pwd)/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH
```

##### 2. Clean Rebuild (After Code Changes)

⚠️ **CRITICAL**: If you modify TLB or simulator source code, you **MUST** perform a clean rebuild to avoid library/binary compatibility issues.

**Symptoms indicating you need a clean rebuild:**
- Segmentation fault during simulator initialization (especially after "Total number of memory sub partition = X")
- Symbol lookup errors: `undefined reference to` or `symbol lookup error`
- Crashes that occur even when your new code is disabled
- Simulator works without your changes but crashes with them

**Clean rebuild procedure:**

```bash
# Step 1: Clean GPGPU-Sim
cd /path/to/accel-sim-framework/gpu-simulator/gpgpu-sim
make clean

# Step 2: Rebuild GPGPU-Sim library
export GPGPUSIM_ROOT=$(pwd)
export CUDA_INSTALL_PATH=/usr/local/cuda
export GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1
make -j8

# Step 3: Clean and rebuild Accel-Sim binary
cd /path/to/accel-sim-framework/gpu-simulator
source ./setup_environment.sh
make clean -C ./
make -j8

# Step 4: Verify new binary timestamp
ls -lh ./bin/release/accel-sim.out

# Step 5: Set library path
export LD_LIBRARY_PATH=$(pwd)/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH
```

**Why clean rebuild is necessary:**
- Header file changes may not trigger recompilation of dependent source files
- Old object files (`.o`) can link against outdated library symbols
- The shared library and binary must be from the same build to avoid symbol mismatches
- Incremental builds can leave stale artifacts causing runtime crashes

##### 3. TLB Configuration

**Basic TLB Configuration:**

Edit `gpgpusim.config` to configure TLB parameters:

```bash
# L1 Data TLB (per-core)
# Format: <entries>:<page_size_KB>:<lookup_latency>:<miss_penalty>
-gpgpu_dtlb_config 128:4:1:80

# L2 Shared TLB (all cores)
# Format: same as L1
-gpgpu_l2tlb_config 1024:4:5:80

# Huge page support (optional, 2MB pages)
-gpgpu_dtlb_2mb_config 64:2048:1:80
-gpgpu_l2tlb_2mb_config 512:2048:5:80
```

**MSHR Configuration (Advanced):**

Enable MSHR for concurrent TLB miss handling with request coalescing:

```bash
# L1 Data TLB with MSHR
# Format: <entries>:<page_size_KB>:<lookup_lat>:<miss_penalty>:<mshr_entries>:<max_merge>
-gpgpu_dtlb_config 128:4:1:80:16:4

# L2 TLB with MSHR
-gpgpu_l2tlb_config 1024:4:5:80:128:8
```

**MSHR Parameter Guidelines:**
- `mshr_entries`: Concurrent TLB misses (L1: 16-128, L2: 64-256)
- `max_merge`: Requests per entry (typical: 4-8)
- Higher values reduce structural hazards but increase area/power
- Too low → many MSHR full events (performance loss)
- Too high → diminishing returns (wasted resources)

##### 4. Running Simulations

**Set environment variables before each run:**

```bash
# CRITICAL: Set LD_LIBRARY_PATH before running
export LD_LIBRARY_PATH=/path/to/accel-sim-framework/gpu-simulator/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH
```

**Run a single simulation:**

```bash
cd /path/to/accel-sim-framework/gpu-simulator

# Run with trace
./bin/release/accel-sim.out \
  -trace /path/to/traces/kernel-1.traceg \
  -config ./gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config \
  -config ./gpgpu-sim/configs/tested-cfgs/SM7_QV100/config_volta_islip.icnt
```

**Quick sanity test:**

```bash
cd sim_run_12.8/bfs-rodinia-2.0-ft/__data_graph4096_txt___data_graph4096_result_txt/QV100-SASS
export LD_LIBRARY_PATH=/path/to/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH

timeout 10 /path/to/accel-sim.out -config ./gpgpusim.config -trace ./traces/kernelslist.g 2>&1 | head -50
# Should see initialization messages, not segfaults
```

##### 5. Verification

**TLB Initialization:**

Successful initialization produces messages like:

```
Created TLB L1D_TLB_000 for core 0: 128 entries, 4 KB pages
Created TLB L1D_TLB_001 for core 1: 128 entries, 4 KB pages
...
Created shared L2 TLB: 1024 entries, 4 KB pages
```

**Multi-Level TLB Operation:**

Check L2 TLB statistics in output. Key indicator: **L2 Hits > 0**

```
============= L1D_TLB_000 Statistics =============
Total Accesses:  12345
Total Hits:      10234
Total Misses:    2111
L2 Hits:         1876  ← Non-zero proves L2 is serving L1 misses
Hit Rate:        0.8289
L2 Hit Rate:     0.8886 (88.86%) [of L1 misses]
==================================================
```

**MSHR Functionality:**

When MSHR is enabled, look for MSHR statistics section:

```
========= TLB MSHR Statistics =========

--- L2 TLB (Shared) ---
MSHR Enabled:    Yes
MSHR Entries:    128
Max Merge:       8
MSHR Hits:       1,234  ← Successful request coalescing
MSHR Merge Fail: 567    ← Entry full (max_merge limit)
MSHR Alloc Fail: 0      ← Table full (structural hazard)
MSHR Hit Rate:   68.50% [of MSHR-eligible misses]

--- L1 TLB Sample (from core 0) ---
MSHR Hits:       27
MSHR Merge Fail: 918
MSHR Alloc Fail: 0
MSHR Hit Rate:   2.86%
```

**MSHR Metrics Explained:**
- **MSHR Hits**: Requests coalesced with existing entry (good - reduces page walks)
- **MSHR Merge Fail**: Entry exists but full (hit max_merge limit)
- **MSHR Alloc Fail**: Table completely full (structural hazard)
- **MSHR Hit Rate**: Percentage of requests successfully coalesced

##### 6. Troubleshooting

**Issue 1: Symbol Lookup Error**

```
./bin/release/accel-sim.out: symbol lookup error: undefined symbol: _ZTI10shd_warp_t
```

**Cause:** The `LD_LIBRARY_PATH` is not set correctly, causing the simulator to link against the system CUDA libraries instead of the GPGPU-Sim libraries.

**Solution:**
```bash
# Set LD_LIBRARY_PATH before running
export LD_LIBRARY_PATH=/path/to/accel-sim-framework/gpu-simulator/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH

# Verify it's set correctly
echo $LD_LIBRARY_PATH

# Check library dependencies
ldd ./bin/release/accel-sim.out | grep libcudart
# Should show: libcudart.so => /path/to/gpgpu-sim/lib/.../libcudart.so
```

**Issue 2: Configuration File Parse Error**

```
GPGPU-Sim ** ERROR: Unknown Option: '//'
GPGPU-Sim ** ERROR: Unknown Option: '//21*1'
```

**Cause:** Configuration files (especially interconnect config files) may contain C++-style comments (`//`) that are not properly handled by the parser.

**Solution:**
```bash
# Replace // comments with # comments in config files
sed -i 's|^//|#|g' ./gpgpu-sim/configs/tested-cfgs/SM7_QV100/config_volta_islip.icnt

# Or edit manually and change:
# FROM: //21*1 fly with 32 flits per packet
# TO:   # 21*1 fly with 32 flits per packet
```

**Issue 3: L2 TLB Not Created (Only L1 TLBs Shown)**

```
Created TLB L1D_TLB_000 for core 0: 128 entries, 4 KB pages
Created TLB L1D_TLB_001 for core 1: 128 entries, 4 KB pages
...
# Missing: "Created shared L2 TLB" message
```

**Cause:** The L2 TLB configuration may not be properly initialized or may be set to `none`.

**Solution:**
```bash
# Check your config file has L2 TLB configuration
grep "gpgpu_l2tlb_config" ./gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config

# Should show something like:
# -gpgpu_l2tlb_config 1024:4:5:80

# If it shows "none", update it to a valid configuration
# Edit the config file and change:
# FROM: -gpgpu_l2tlb_config none
# TO:   -gpgpu_l2tlb_config 1024:4:5:80

# Rebuild after config changes
cd /path/to/accel-sim-framework/gpu-simulator
source setup_environment.sh
make -j8
```

**Issue 4: Simulator Crashes After Code Changes**

**Symptoms:** Segmentation fault during initialization, especially after "Total number of memory sub partition = X"

**Solution:** See **Section 2: Clean Rebuild** above for detailed procedure.

**Issue 5: Configuration File Not Found**

```
ERROR: Could not open config file: ./gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config
```

**Cause:** Running from wrong directory or incorrect relative paths.

**Solution:**
```bash
# Run from gpu-simulator directory
cd /path/to/accel-sim-framework/gpu-simulator

# Use absolute paths for traces
./bin/release/accel-sim.out \
  -trace /absolute/path/to/traces/kernel-1.traceg \
  -config $(pwd)/gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config
```

**Issue 6: No TLB Statistics in Output**

**Cause:** TLB may be disabled in configuration (`-gpgpu_dtlb_config none`).

**Solution:**
```bash
# Enable TLB in your config file
-gpgpu_dtlb_config 128:4:1:80    # Enable L1 TLB
-gpgpu_l2tlb_config 1024:4:5:80  # Enable L2 TLB (optional)

# Rebuild and re-run
```

#### Complete Working Example

Here's a complete end-to-end example that includes all necessary steps:

```bash
# 1. Navigate to simulator directory
cd /path/to/accel-sim-framework/gpu-simulator

# 2. Build the simulator
source setup_environment.sh
make clean
make -j8

# 3. Verify config file has TLB enabled
grep "gpgpu_.*tlb_config" gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config
# Should show:
# -gpgpu_dtlb_config 128:4:1:80
# -gpgpu_l2tlb_config 1024:4:5:80

# 4. Fix interconnect config file comments (if needed)
sed -i 's|^//|#|g' gpgpu-sim/configs/tested-cfgs/SM7_QV100/config_volta_islip.icnt

# 5. Set LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$(pwd)/gpgpu-sim/lib/gcc-13.3.0/cuda-12080/release:$LD_LIBRARY_PATH

# 6. Run simulation with TLB enabled
./bin/release/accel-sim.out \
  -trace ../hw_run/rodinia_2.0-ft/9.1/bfs-rodinia-2.0-ft/__data_graph4096_txt___data_graph4096_result_txt/traces/kernel-1.traceg \
  -config gpgpu-sim/configs/tested-cfgs/SM7_QV100/gpgpusim.config \
  > simulation_output.log 2>&1

# 7. Verify TLB initialization
grep "Created.*TLB" simulation_output.log | head -5
# Expected output:
# Created TLB L1D_TLB_000 for core 0: 128 entries, 4 KB pages
# Created TLB L1D_TLB_001 for core 1: 128 entries, 4 KB pages
# ...
# Created shared L2 TLB: 1024 entries, 4 KB pages

# 8. Check TLB statistics after simulation completes
grep -A10 "L1 Data TLB Statistics" simulation_output.log

# 9. Verify L2 TLB is serving misses
grep "L2 Hits:" simulation_output.log
# Expected: L2 Hits should be > 0 if L2 TLB is configured and working
```

**Using with Job Launcher:**

The recommended way to run simulations is using the job launcher framework, which handles environment setup automatically:

```bash
# Run from accel-sim-framework root directory
cd /path/to/accel-sim-framework

# Run with job launcher (handles LD_LIBRARY_PATH automatically)
./util/job_launching/run_simulations.py \
  -B rodinia_2.0-ft \
  -C QV100-SASS \
  -T ./hw_run/traces/device-0/9.1/ \
  -N my-tlb-test

# Monitor progress
./util/job_launching/monitor_func_test.py -v -N my-tlb-test

# Collect statistics including TLB metrics
./util/job_launching/get_stats.py -N my-tlb-test | tee stats.csv
```

**Note:** The job launcher scripts in `./util/job_launching/` automatically set up the environment including `LD_LIBRARY_PATH`, so you don't need to manually export it when using `run_simulations.py`.

##### 7. Additional Resources

**Key Implementation Files:**

| File | Description |
|------|-------------|
| `gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu-tlb.h` | TLB class definitions, MSHR implementation |
| `gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu-tlb.cc` | TLB logic, access handling, statistics |
| `gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.h` | TLB integration in shader cores |
| `gpu-simulator/gpgpu-sim/src/gpgpu-sim/shader.cc` | TLB in memory pipeline |
| `gpu-simulator/gpgpu-sim/src/gpgpu-sim/gpu-sim.cc` | TLB statistics reporting |

**Power Modeling Integration:**

The TLB implementation is fully integrated with AccelWattch power modeling. After simulation, TLB power statistics are reported in AccelWattch XML output files:

```xml
<component id="system.core0.dtlb" name="dtlb">
  <stat name="dynamic_power">...</stat>
  <stat name="leakage_power">...</stat>
  <!-- TLB access energy, page walk energy, etc. -->
</component>
```

Power components include:
- **Dynamic power**: Energy per TLB access (hit and miss)
- **Leakage power**: Static power consumption
- **Page walk energy**: Additional energy for address translation

**Documentation:**

For detailed implementation information, design decisions, and development history, see:
- [TLB_IMPLEMENTATION_PLAN.md](TLB_IMPLEMENTATION_PLAN.md) - Complete TLB architecture and implementation guide
- [GPGPU-Sim 4.0 Documentation](https://github.com/accel-sim/accel-sim-framework/blob/dev/gpu-simulator/gpgpu-sim4.md) - Performance model details
- [AccelWattch Documentation](AccelWattch.md) - Power modeling framework

---

### Accel-Sim Correlator
A tool that matches, plots and correlates statistics from the performance model with real hardware statistics generated by profiling tools. To use the correlator, you must first generate hardware output and simulation statistics. To generate output from the GPU, use the scripts in [./util/hw_stats](./util/hw_stats).
For example, to generate the profiler numbers for the short-running apps in our running example, do the following:

> Note: this step assumes you have already built the apps using the instructions from [simple example](#a-simple-example) in the [tracer section](#accel-sim-tracer).
```bash
./util/hw_stats/run_hw.py -B rodinia_2.0-ft
```

> Note: Different cards support different profilers. By default - this script will use nvprof. However, you can use nsight-cli instead using:
```bash
./util/hw_stats/run_hw.py -B rodinia_2.0-ft --nsight_profiler --disable_nvprof
```

All the stats will be output in:
```bash
./hw_run/...
```

> Note: that in order to correlate our running example with your local machine - you need to have a QV100 card.

However - we also provide a comprehensive suite of hardware profiling results, which can be obtained by running:
```bash
./util/hw_stats/get_hw_data.sh
```

Now you can use the statistics from the simulation run you did in (2) to correlate with these results.
To generate stats that can be correlated - do the following:
```bash
./util/job_launching/get_stats.py -R -k -K -B rodinia_2.0-ft -C QV100-SASS | tee per.kernel.stats.csv
```

To run the correlator - do the following:
```
./util/plotting/plot-correlation.py -c per.kernel.stats.csv -H ./hw_run/QUADRO-V100/device-0/9.1/
```

The script may take a few minutes to run (primarily because it is parsing a large amount of hardware data for >150 apps).
Stdout will print the summary of counters error, correlation, etc. and a set of correlation plots will be generated
in:
```
./util/plotting/correl-html/
```

Here you will find interactive HTML plots, csvs and textual summaries of how well the simulator correlated against hardware on both a per-kernel and per-app basis.
Note that the simple tests we ran in this tutorial are short running and not generally representative of scaled GPU apps and are just meant to quickly validate you can get Accel-Sim working.
For a true validation, you should attempt correlating the fully-scaled set of apps used in the paper.
**These will take hours to run (even on a cluster), and some consume significant memory**, but can be run using:

```bash
./util/job_launching/run_simulations.py -B rodinia-3.1,GPU_Microbenchmark,sdk-4.2-scaled,parboil,polybench,cutlass_5_trace,Deepbench_nvidia -C QV100-SASS -T ~/../common/accel-sim/traces/tesla-v100/latest/ -N all-apps -M 70G

# Once complete, collect the stats and plot
./util/job_launching/get_stats.py -k -K -R -N all-apps | tee all-apps.csv
./util/plotting/plot-correlation.py -c all-apps.csv -H ./hw_run/QUADRO-V100/device-0/9.1/
```

### Accel-Sim Tuner

An automated tuner that automates configuration file generation from a detailed microbenchmark suite. You need to provide a C header file `hw_def` that contains minimal information about the hardware model. This file is used to configure and tune the microbenchmarks for the unduerline hardware. See an example of Ampere RTX 3060 card [here](https://github.com/accel-sim/accel-sim-framework/blob/dev/util/tuner/GPU_Microbenchmark/hw_def/ampere_RTX3070_hw_def.h). Then, compile and run the microbenchmarks and the tuner:

```bash
# Make sure PATH includes nvcc
# If your hardware has new compute capability, ensure to add it in the /GPU_Microbenchmark/common/common.mk
# Compile microbenchmarks
make -C ./util/tuner/GPU_Microbenchmark/

# Set the device id that you want to tune to
# If you do not know the device id, run ./tuner/GPU_Microbenchmark/bin/list_devices
export CUDA_VISIBLE_DEVICES=0

# Run the ubench and save output in stats.txt
./util/tuner/GPU_Microbenchmark/run_all.sh | tee stats.txt
# Run the tuner with the stats.txt from the previous step
./util/tuner/tuner.py -s stats.txt
```

The tuner.py script will parse the microbenchmarks output and generate a folder with the same device name (e.g. "RTX_3060"). The folder will contain the config files for GPGPU-Sim performance model and Accel-Sim trace-driven front-end that matche and model the underline hardware as much as possible. For more detilas about the Accel-Sim tuner and the microbemcakring suite, read [this](https://github.com/accel-sim/accel-sim-framework/tree/dev/util/tuner#readme).


### How do I quickly just run what GitHub action runs?

Install docker, then simply run:

```bash
docker run -v `pwd`:/accel-sim:rw ghcr.io/accel-sim/accel-sim-framework:ubuntu-24.04-cuda-12.8 /bin/bash short-tests.sh
```

If something is dying and you want to debug it - you can always run it in interactive mode:

```bash
docker run -it -v `pwd`:/accel-sim:rw ghcr.io/accel-sim/accel-sim-framework:ubuntu-24.04-cuda-12.8 /bin/bash
```

Then from within the docker run:
```bash
./short-tests.sh
```

You can also play around and do stuff inside the image (even debug the
simulator) - if you want to do this, installing gdb will help:
```bash
apt-get install gdb
```

Don't want to install docker?
Just use a linux distro with the packages detailed in dependencies, set
`CUDA_INSTALL_PATH`./short-tests.sh, the run `./short-tests.sh`.


## AccelWattch Overview

![AccelWattch Overview](https://github.com/VijayKandiah/accel-sim.github.io/blob/master/assets/img/accelwattch-flowchart.svg)

1. **Running AccelWattch SASS SIM**: To run *the simple example from bullet 1* with AccelWattch power estimations enabled using the *AccelWattch SASS SIM* model,
```bash
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -C GV100-Accelwattch_SASS_SIM -T ./hw_run/traces/device-<device-num>/<cuda-version>/ -N myTest
```
This will use the *AccelWattch SASS SIM* xml configuration file for the power model. The configuration files for the AccelWattch power model presented in our [MICRO 2021 paper](http://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf) can be found [here](https://github.com/accel-sim/gpgpu-sim_distribution/tree/release-accelwattch/configs/tested-cfgs/SM7_QV100). Please look at `./util/job_launching/configs/define-standard-cfgs.yml` for a list of provided AccelWattch configurations. The *AccelWattch HYBRID* configuration provided there uses activity factors for L2 and NOC from Accel-Sim and the rest from hardware performance counters. You can create your own *AccelWattch HYBRID* configuration in this file with a different mix of AccelWattch activity factors from Accel-Sim and hardware execution.
Upon completion of simulations, AccelWattch power estimations are stored in a *accelwattch_power_report.log* in a per-kernel format in the run directory.

2. **Running AccelWattch HW or AccelWattch HYBRID:** To run *the simple example from bullet 1* with *AccelWattch HW* or *AccelWattch HYBRID* configurations,
```bash
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -a -C <GV100-Accelwattch_SASS_HW or GV100-Accelwattch_SASS_HYBRID> -T ./hw_run/traces/device-<device-num>/<cuda-version>/ -N myTest
```
Note that *AccelWattch HW* and *AccelWattch HYBRID* configurations require hardware performance counter information for the target application stored in a *hw_perf.csv* file in the run directory. A sample *hw_perf.csv* file with performance counter information collected from a GV100 card for validation suite benchmarks used in our [MICRO 2021 paper](http://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf) is copied over to the run directory by default with the above *run_simulations.py* command. The *-a* argument for *run_simulations.py* is used to feed the application name to AccelWattch. Please make sure that there is a hardware performance counter information entry with the same application name in *hw_perf.csv* for AccelWattch to obtain activity factors from. Please look at example entries in the provided `./util/accelwattch/accelwattch_hw_profiler/hw_perf.csv`.

3. **Running AccelWattch PTX SIM**: To run *the simple example from bullet 1* with AccelWattch power estimations enabled using the *AccelWattch PTX SIM* model,
```bash
./util/job_launching/run_simulations.py -B rodinia_2.0-ft -C GV100-Accelwattch_PTX_SIM -N myTest
```

4. **Hardware Power and Performance Profiler**: The AccelWattch hardware profiler scripts are located at `./util/accelwattch/accelwattch_hw_profiler/` in this repository. For more information on how to use them, please look at [this](https://github.com/accel-sim/accel-sim-framework/blob/release/AccelWattch.md#hardware-profiling-for-accelwattch-validation) section in our MICRO'21 Artifact Manual.

5. **Microbenchmarks and Quadratic Optimization Solver**: The source code for the microbenchmarks used for AccelWattch dynamic power modeling are located [here](https://github.com/accel-sim/gpu-app-collection/tree/release-accelwattch/src/cuda/accelwattch-ubench) and can be compiled by following the README [here](https://github.com/accel-sim/gpu-app-collection/tree/release-accelwattch). The Quadratic Optimization Solver MATLAB script is located at `./util/accelwattch/quadprog_solver.m`.

6. **SASS to Power Component Mapping**: The header file `gpu-simulator/ISA_Def/accelwattch_component_mapping.h` contains the Accel-Sim instruction opcode to AccelWattch power component mapping and can be extended to support new SASS instructions for future architectures. Please look at the *opcode.h* files for respective GPU Architectures in the same directory `gpu-simulator/ISA_Def/` for SASS instruction to Accel-Sim opcode mapping.
