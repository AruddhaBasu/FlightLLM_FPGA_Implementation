// ============================================================================
//  FlightLLM -- Global configuration header (defs.vh)
// ----------------------------------------------------------------------------
//  FlightLLM: Efficient Large Language Model Inference with a Complete
//  Mapping Flow on FPGAs  (ACM FPGA '24, Zeng et al.)
//
//  This header plays the role of the paper's "RTL Config" produced by the
//  RTL generator (Sec. 5.3 / 5.4).  The generator instantiates the design
//  with platform-specific parallelism (DSP count, buffer sizes, bandwidth)
//  by adjusting the parameters below.  The whole accelerator hierarchy is
//  "configurable" exactly as described in the paper.
//
//  Data types follow the paper: INT8 activations and weights, INT32
//  accumulators (a single DSP48 packs TWO INT8 MACs).
// ============================================================================
`ifndef FLIGHTLLM_DEFS_VH
`define FLIGHTLLM_DEFS_VH

// ----------------------------- Data widths ---------------------------------
`define AW        8          // activation width  (INT8)
`define WW        8          // weight width      (INT8)
`define ACCW      32         // per-lane accumulator width

// ------------------- Configurable Sparse DSP chain -------------------------
// A VPU = one CSD-Chain = K DSP groups (DG). Each DG = SPD DSP48 cores
// cascaded in a *fixed* manner. DGs are cascaded through a *configurable*
// path (Sparse-MUX / Reduction-Node / Z-MUX / Overflow-Adjust).
`define K         4          // number of DSP groups per VPU
`define SPD       2          // DSP48 cores per group (fixed cascade)
`define MUXW      8          // sparse-MUX input width (M of the N:M pattern)
`define LSPW      18         // lane width inside a packed DSP48 (paper: 18 bits / activation)
`define PW        48         // packed DSP48 accumulator width (P register)
`define SEG_DSP   8          // max DSP48 MACs per OAU segment (paper Sec. 3.2.1)

// Derived
`define NLANE     (`K * `SPD)        // DSP48 cores (MAC lanes) per VPU
`define SELW      ($clog2(`MUXW))    // sparse-MUX select width

// --------------------------- Hierarchy sizes -------------------------------
`define VPU_PER_MPU   2      // VPUs per Matrix Processing Unit
`define MPU_PER_MPE   2      // MPUs per Matrix Processing Engine
`define CORE_NUM      2      // computing cores in the top-level accelerator

// MPE output tile: N_J weight rows processed in parallel, two activation
// rows (lane A / lane B) per pass.
`define N_J       (`VPU_PER_MPU * `MPU_PER_MPE)
`define DIM_K     (`NLANE)   // reduction length per pass == VPU chain length

// -------------------- Multi-core / multi-SLR placement -------------------
// Alveo U280 is an SSI device with 3 super logic regions (SLRs).  The memory
// controller (HBM ports) sits in SLR0; each computing core is placed in one SLR
// and every SLR crossing on the core<->memory path is pipelined.
`define SLR_NUM     3          // SLRs on the target device (U280)
`define SLR_MC      0          // SLR hosting the memory controller / HBM ports
`define SLR_STAGES  2          // register stages per SLR crossing (each way)
`define CORE_STRIDE 16         // off-chip words per core (region base = core*16)

// ----------------------------- SFU vector width ----------------------------
`define DIM_V     16         // element count of SFU vectors (softmax/layernorm)

// ----------------------------- Instruction -------------------------------
`define OPW       4          // opcode width

// ISA opcodes (Sec. 5.1)
`define OP_LD     4'h0
`define OP_ST     4'h1
`define OP_MM     4'h2
`define OP_MV     4'h3
`define OP_MISC   4'h4
`define OP_SYS    4'h5

`endif
