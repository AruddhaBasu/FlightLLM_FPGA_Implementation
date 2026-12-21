// ============================================================================
//  FlightLLM -- tb_mpe.v
//  Unit test for the unified Matrix Processing Engine:
//    1. GEMM (MM mode): 2 activation rows x N_J weight rows, K-dim reduction,
//    2. GEMV (MV mode): single activation vector,
//    3. K-dim tiling: multi-pass accumulation through the output accumulators.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_mpe;

  localparam N_J   = `N_J;     // 4 weight rows
  localparam DIM_K = `DIM_K;   // 8 reduction length

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg  mode, accum_rst, accum_en;
  reg  signed [DIM_K*`AW-1:0] act_a, act_b;
  reg  signed [N_J*DIM_K*`WW-1:0] w;

  wire signed [N_J*`ACCW-1:0] out_a, out_b;

  mpe #(.N_J(N_J), .DIM_K(DIM_K)) dut (
    .clk(clk), .rst_n(rst_n),
    .mode(mode), .accum_rst(accum_rst), .accum_en(accum_en),
    .act_a(act_a), .act_b(act_b), .w(w),
    .group_break({N_J*`K{1'b0}}),
    .sel_a({N_J*DIM_K*`SELW{1'b0}}),
    .sel_b({N_J*DIM_K*`SELW{1'b0}}),
    .out_a(out_a), .out_b(out_b)
  );

  integer errs = 0;
  integer j, k;

  integer ref_a [0:N_J-1];
  integer ref_b [0:N_J-1];

  task wait_clks;
    input integer n;
    integer i;
    begin
      for (i = 0; i < n; i = i + 1) @(posedge clk);
    end
  endtask

  task compute_ref;
    begin
      for (j = 0; j < N_J; j = j + 1) begin
        ref_a[j] = 0; ref_b[j] = 0;
        for (k = 0; k < DIM_K; k = k + 1) begin
          ref_a[j] = ref_a[j] +
            $signed(act_a[k*`AW +: `AW]) * $signed(w[j*DIM_K*`WW + k*`WW +: `WW]);
          ref_b[j] = ref_b[j] +
            $signed(act_b[k*`AW +: `AW]) * $signed(w[j*DIM_K*`WW + k*`WW +: `WW]);
        end
      end
    end
  endtask

  task check_out;
    begin
      for (j = 0; j < N_J; j = j + 1) begin
        if ($signed(out_a[j*`ACCW +: `ACCW]) !== ref_a[j]) begin
          $display("FAIL  out_a[%0d] : got %0d exp %0d",
                   j, $signed(out_a[j*`ACCW +: `ACCW]), ref_a[j]);
          errs = errs + 1;
        end else
          $display("PASS  out_a[%0d] = %0d", j, ref_a[j]);
        if ($signed(out_b[j*`ACCW +: `ACCW]) !== ref_b[j]) begin
          $display("FAIL  out_b[%0d] : got %0d exp %0d",
                   j, $signed(out_b[j*`ACCW +: `ACCW]), ref_b[j]);
          errs = errs + 1;
        end else
          $display("PASS  out_b[%0d] = %0d", j, ref_b[j]);
      end
    end
  endtask

  initial begin
    $display("================ TB_MPE ================");

    // release reset
    mode = 0; accum_rst = 1; accum_en = 0;
    act_a = 0; act_b = 0; w = 0;
    wait_clks(2); rst_n = 1; wait_clks(2);

    // ---- 1) GEMM (MM mode, 2 rows x 4 cols output) ----------------------
    for (k = 0; k < DIM_K; k = k + 1) begin
      act_a[k*`AW +: `AW] = $signed(k - 4);       // -4..3
      act_b[k*`AW +: `AW] = $signed(2*k - 8);     // -8..6
    end
    for (j = 0; j < N_J; j = j + 1)
      for (k = 0; k < DIM_K; k = k + 1)
        w[j*DIM_K*`WW + k*`WW +: `WW] = $signed((j+1)*(k+1));

    accum_rst = 1; wait_clks(1);
    accum_rst = 0; wait_clks(2);
    compute_ref; check_out;

    // ---- 2) GEMV (MV mode): zero lane B ---------------------------------
    for (k = 0; k < DIM_K; k = k + 1) act_b[k*`AW +: `AW] = 0;
    accum_rst = 1; wait_clks(1);
    accum_rst = 0; wait_clks(2);
    compute_ref; check_out;

    // ---- 3) K-dim tiling / accumulation ----------------------------------
    // pass 1: keep only k=0..3
    for (j = 0; j < N_J; j = j + 1)
      for (k = 4; k < DIM_K; k = k + 1)
        w[j*DIM_K*`WW + k*`WW +: `WW] = 0;
    accum_rst = 1; wait_clks(1);
    accum_rst = 0; accum_en = 0; wait_clks(2);   // acc <= partial(pass1)

    // pass 2: keep only k=4..7
    for (j = 0; j < N_J; j = j + 1) begin
      for (k = 0; k < 4; k = k + 1)
        w[j*DIM_K*`WW + k*`WW +: `WW] = 0;
      for (k = 4; k < DIM_K; k = k + 1)
        w[j*DIM_K*`WW + k*`WW +: `WW] = $signed((j+1)*(k+1));
    end
    accum_en = 1; wait_clks(1);                  // acc <= acc + partial(pass2)
    accum_en = 0;

    // restore full weights so the reference matches the full 8-term GEMM
    for (j = 0; j < N_J; j = j + 1)
      for (k = 0; k < DIM_K; k = k + 1)
        w[j*DIM_K*`WW + k*`WW +: `WW] = $signed((j+1)*(k+1));
    wait_clks(1);
    compute_ref; check_out;

    wait_clks(4);
    $display("================ TB_MPE : %0d errors ================", errs);
    if (errs == 0) $display("ALL MPE TESTS PASSED");
    else           $display("MPE TESTS FAILED");
    $finish;
  end

endmodule
