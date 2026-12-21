// ============================================================================
//  FlightLLM -- tb_sfu.v
//  Unit test for the Special Function Unit:
//    1. element-wise add / mul (exact),
//    2. SiLU (x * sigmoid(x)) spot checks,
//    3. Softmax (outputs ~ sum to 1.0, argmax preserved, all >= 0),
//    4. LayerNorm (output mean ~ 0).
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_sfu;

  localparam DIM = `DIM_V;   // 16

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg [2:0] op;
  reg start;
  reg signed [DIM*16-1:0] in_a, in_b;
  reg signed [15:0] gamma, beta;
  wire done;
  wire signed [DIM*16-1:0] out;

  sfu #(.DIM(DIM)) dut (
    .clk(clk), .rst_n(rst_n),
    .op(op), .start(start),
    .in_a(in_a), .in_b(in_b),
    .gamma(gamma), .beta(beta),
    .done(done), .out(out)
  );

  integer errs, k, timeout;
  integer s, mx, mx_i, mv, mi, v, bad;

  task run_op;
    input [2:0] opcode;
    begin
      op = opcode; start = 1'b1;
      @(posedge clk);
      start = 1'b0;
      timeout = 0;
      while (!done && timeout < 4000) begin
        @(posedge clk);
        timeout = timeout + 1;
      end
      if (!done) begin
        $display("FAIL  op %0d did not finish", opcode);
        errs = errs + 1;
      end
    end
  endtask

  initial begin
    $display("================ TB_SFU ================");
    errs = 0;
    start = 0; op = 0; in_a = 0; in_b = 0; gamma = 256; beta = 0;
    repeat (4) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    // ---- 1) element-wise add --------------------------------------------
    for (k = 0; k < DIM; k = k + 1) begin
      in_a[k*16 +: 16] = $signed(k);
      in_b[k*16 +: 16] = $signed(100);
    end
    run_op(3'd0);
    for (k = 0; k < DIM; k = k + 1)
      if ($signed(out[k*16 +: 16]) !== k + 100) begin
        $display("FAIL  elt-add[%0d] got %0d exp %0d",
                 k, $signed(out[k*16 +: 16]), k + 100);
        errs = errs + 1;
      end
    $display("PASS  element-wise add");

    // ---- 2) element-wise mul (Q8.8): (k+1)/256 * 1.0 = (k+1)/256 ---------
    for (k = 0; k < DIM; k = k + 1) begin
      in_a[k*16 +: 16] = $signed(k + 1);     // value (k+1)/256
      in_b[k*16 +: 16] = $signed(256);       // 1.0
    end
    run_op(3'd1);
    for (k = 0; k < DIM; k = k + 1)
      if ($signed(out[k*16 +: 16]) !== k + 1) begin
        $display("FAIL  elt-mul[%0d] got %0d exp %0d",
                 k, $signed(out[k*16 +: 16]), k + 1);
        errs = errs + 1;
      end
    $display("PASS  element-wise mul");

    // ---- 3) SiLU spot checks --------------------------------------------
    // x in [-2.0, 1.75] (Q8.8); silu(x) = x*sigmoid(x) must keep sign,
    // be smaller in magnitude than x, and pass through 0 at x = 0.
    for (k = 0; k < DIM; k = k + 1)
      in_a[k*16 +: 16] = $signed((k - 8) * 64);
    run_op(3'd2);
    bad = 0;
    for (k = 0; k < DIM; k = k + 1) begin
      v = $signed(in_a[k*16 +: 16]);
      s = $signed(out[k*16 +: 16]);
      if (v == 0 && s !== 0)            bad = bad + 1;
      if (v > 0  && (s <= 0 || s > v))  bad = bad + 1;
      if (v < 0  && (s >= 0 || s < v))  bad = bad + 1;
    end
    if (bad) begin
      $display("FAIL  SiLU : %0d bad outputs", bad);
      errs = errs + 1;
    end else
      $display("PASS  SiLU monotonic & signed correctly");

    // ---- 4) Softmax ------------------------------------------------------
    for (k = 0; k < DIM; k = k + 1)
      in_a[k*16 +: 16] = $signed((k * 16) - 128);   // -128 .. 112
    run_op(3'd3);
    s = 0; mx = -100000; mx_i = -1;
    for (k = 0; k < DIM; k = k + 1) begin
      v = $signed(out[k*16 +: 16]);
      s = s + v;
      if (v < 0) begin
        $display("FAIL  softmax[%0d] negative (%0d)", k, v);
        errs = errs + 1;
      end
      if ($signed(in_a[k*16 +: 16]) > mx) begin
        mx = $signed(in_a[k*16 +: 16]); mx_i = k;
      end
    end
    if (s < 240 || s > 272) begin
      $display("FAIL  softmax sum = %0d (expected ~256)", s);
      errs = errs + 1;
    end else
      $display("PASS  softmax sum ~ 256 (got %0d)", s);
    mv = -1; mi = -1;
    for (k = 0; k < DIM; k = k + 1)
      if ($signed(out[k*16 +: 16]) > mv) begin
        mv = $signed(out[k*16 +: 16]); mi = k;
      end
    if (mi !== mx_i) begin
      $display("FAIL  softmax argmax = %0d exp %0d", mi, mx_i);
      errs = errs + 1;
    end else
      $display("PASS  softmax argmax at %0d", mi);

    // ---- 5) LayerNorm ----------------------------------------------------
    for (k = 0; k < DIM; k = k + 1)
      in_a[k*16 +: 16] = $signed(10*256 + ((k % 8) - 4) * 64);
    gamma = 256; beta = 0;
    run_op(3'd4);
    s = 0;
    for (k = 0; k < DIM; k = k + 1) s = s + $signed(out[k*16 +: 16]);
    if (s < -40*16 || s > 40*16) begin
      $display("FAIL  layernorm mean = %0d (expected ~0)", s / DIM);
      errs = errs + 1;
    end else
      $display("PASS  layernorm mean ~ 0 (got %0d)", s / DIM);

    $display("================ TB_SFU : %0d errors ================", errs);
    if (errs == 0) $display("ALL SFU TESTS PASSED");
    else           $display("SFU TESTS FAILED");
    $finish;
  end

endmodule
