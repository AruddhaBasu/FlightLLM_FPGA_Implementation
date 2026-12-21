// ============================================================================
//  FlightLLM -- mpu.v  (Matrix Processing Unit)
// ----------------------------------------------------------------------------
//  "The MPU is composed of multiple vector processing units (VPUs)."
//  (paper Sec. 3.2).  An MPU contains VPU_N VPUs, each computing two dot
//  products (lanes A/B) against its own weight row.  The same activation
//  vectors (act_a, act_b) are broadcast to every VPU in the MPU, realising
//  weight-stationary / activation-streaming dataflow (Fig. 5).
//
//  All VPU parameters are inherited; DIM_K == NLANE == MUXW (reduction
//  length equals the DSP-chain length) in this configuration.
// ============================================================================
`include "defs.vh"

module mpu #(
  parameter VPU_N = `VPU_PER_MPU,   // VPUs per MPU
  parameter K      = `K,
  parameter SPD    = `SPD,
  parameter AW     = `AW,
  parameter WW     = `WW,
  parameter ACCW   = `ACCW,
  parameter MUXW   = `MUXW,
  parameter DIM_K  = `DIM_K
)(
  input  wire clk,
  input  wire rst_n,

  // Broadcast activation vectors (one per lane A / lane B).
  input  wire signed [DIM_K*AW-1:0] act_a,
  input  wire signed [DIM_K*AW-1:0] act_b,

  // Weights: VPU_N rows x DIM_K elements.
  input  wire signed [VPU_N*DIM_K*WW-1:0] w,

  input  wire mode,                                  // 0 dense / 1 sparse
  input  wire [VPU_N*K-1:0]             group_break, // per-VPU reduction nodes
  input  wire [VPU_N*DIM_K*$clog2(MUXW)-1:0] sel_a, // per-VPU sparse indices
  input  wire [VPU_N*DIM_K*$clog2(MUXW)-1:0] sel_b,

  output wire signed [VPU_N*ACCW-1:0]   out_a,       // lane-A results
  output wire signed [VPU_N*ACCW-1:0]   out_b        // lane-B results
);

  localparam NLANE = K * SPD;
  localparam SELW  = $clog2(MUXW);

  genvar v;
  generate
    for (v = 0; v < VPU_N; v = v + 1) begin : gen_vpu
      vpu #(.K(K), .SPD(SPD), .AW(AW), .WW(WW), .ACCW(ACCW), .MUXW(MUXW), .NLANE(NLANE)) u_vpu (
        .clk          (clk),
        .rst_n        (rst_n),
        .w            (w[v*DIM_K*WW +: DIM_K*WW]),
        .pool_a       (act_a),
        .pool_b       (act_b),
        .sel_a        (sel_a[v*NLANE*SELW +: NLANE*SELW]),
        .sel_b        (sel_b[v*NLANE*SELW +: NLANE*SELW]),
        .mode         (mode),
        .group_break  (group_break[v*K +: K]),
        .out_a        (out_a[v*ACCW +: ACCW]),
        .out_b        (out_b[v*ACCW +: ACCW]),
        .group_out_a  (),
        .group_out_b  ()
      );
    end
  endgenerate

endmodule
