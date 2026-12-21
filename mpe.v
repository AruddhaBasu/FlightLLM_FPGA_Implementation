// ============================================================================
//  FlightLLM -- mpe.v  (unified Matrix Processing Engine)
// ----------------------------------------------------------------------------
//  "The MPE handles all matrix (dense and sparse) operations ... includes
//  multiple MPUs, which transfer weights from the weight buffer using the
//  streaming approach.  The activation buffer and the global buffer store the
//  input and output activations."  (paper Sec. 3.2)
//
//  The MPE supports GEMM / SpMM (MM mode) and GEMV / SpMV (MV mode) on the
//  same hardware (Fig. 5(b)/(c)); SDDMM is handled as multiple block-wise
//  GEMMs by the instruction scheduler (Sec. 3.2.3).
//
//  Output accumulators allow tiling the K dimension across passes and the
//  double-buffered overlap of computation and memory access (Sec. 3.2.2).
// ============================================================================
`include "defs.vh"

module mpe #(
  parameter MPU_N   = `MPU_PER_MPE,  // MPUs per MPE
  parameter VPU_N   = `VPU_PER_MPU,
  parameter K       = `K,
  parameter SPD     = `SPD,
  parameter AW      = `AW,
  parameter WW      = `WW,
  parameter ACCW    = `ACCW,
  parameter MUXW    = `MUXW,
  parameter DIM_K   = `DIM_K,
  parameter N_J     = `N_J           // weight rows in parallel = MPU_N*VPU_N
)(
  input  wire clk,
  input  wire rst_n,

  // ---- control ----------------------------------------------------------
  input  wire mode,                                 // 0 = dense, 1 = sparse (N:M)
  input  wire accum_rst,                            // reset accumulators (new tile)
  input  wire accum_en,                             // 1 = accumulate (K tiling)

  // ---- data --------------------------------------------------------------
  input  wire signed [DIM_K*AW-1:0] act_a,          // activation vectors
  input  wire signed [DIM_K*AW-1:0] act_b,
  input  wire signed [N_J*DIM_K*WW-1:0] w,          // weight tile (N_J rows x DIM_K)

  input  wire [N_J*K-1:0]             group_break,
  input  wire [N_J*DIM_K*$clog2(MUXW)-1:0] sel_a,
  input  wire [N_J*DIM_K*$clog2(MUXW)-1:0] sel_b,

  output wire signed [N_J*ACCW-1:0]   out_a,        // C[i0][:] = act_a . W^T
  output wire signed [N_J*ACCW-1:0]   out_b         // C[i1][:] = act_b . W^T
);

  localparam VPU_TOT = MPU_N * VPU_N;               // == N_J
  localparam SELW    = $clog2(MUXW);

  wire signed [N_J*ACCW-1:0] partial_a;
  wire signed [N_J*ACCW-1:0] partial_b;

  genvar m;
  generate
    for (m = 0; m < MPU_N; m = m + 1) begin : gen_mpu
      mpu #(.VPU_N(VPU_N), .K(K), .SPD(SPD), .AW(AW), .WW(WW), .ACCW(ACCW),
            .MUXW(MUXW), .DIM_K(DIM_K)) u_mpu (
        .clk         (clk),
        .rst_n       (rst_n),
        .act_a       (act_a),
        .act_b       (act_b),
        .w           (w[m*VPU_N*DIM_K*WW +: VPU_N*DIM_K*WW]),
        .mode        (mode),
        .group_break (group_break[m*VPU_N*K +: VPU_N*K]),
        .sel_a       (sel_a[m*VPU_N*DIM_K*SELW +: VPU_N*DIM_K*SELW]),
        .sel_b       (sel_b[m*VPU_N*DIM_K*SELW +: VPU_N*DIM_K*SELW]),
        .out_a       (partial_a[m*VPU_N*ACCW +: VPU_N*ACCW]),
        .out_b       (partial_b[m*VPU_N*ACCW +: VPU_N*ACCW])
      );
    end
  endgenerate

  // ---- output accumulators (K-dim tiling / double-buffer support) --------
  reg signed [N_J*ACCW-1:0] acc_a, acc_b;
  integer kk;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc_a <= {N_J*ACCW{1'b0}};
      acc_b <= {N_J*ACCW{1'b0}};
    end else if (accum_rst) begin
      acc_a <= {N_J*ACCW{1'b0}};
      acc_b <= {N_J*ACCW{1'b0}};
    end else if (accum_en) begin
      for (kk = 0; kk < N_J; kk = kk + 1) begin
        acc_a[kk*ACCW +: ACCW] <= acc_a[kk*ACCW +: ACCW] + partial_a[kk*ACCW +: ACCW];
        acc_b[kk*ACCW +: ACCW] <= acc_b[kk*ACCW +: ACCW] + partial_b[kk*ACCW +: ACCW];
      end
    end else begin
      acc_a <= partial_a;
      acc_b <= partial_b;
    end
  end

  assign out_a = acc_a;
  assign out_b = acc_b;

endmodule
