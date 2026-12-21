// ============================================================================
//  FlightLLM -- tb_mmu.v
//  Unit test for the Memory Management Unit:
//    1. parallel mixed-precision dequantization (2/3/4-bit -> INT8),
//    2. address generation and HBM-channel partitioning (striping).
//
//  NOTE: the dequant path is a 2-stage pipeline (dequant register + MMU
//  register), so `deq_valid` is held for two clocks before sampling.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_mmu;

  localparam NCH = 8;
  localparam BW  = 4;

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg  [NCH*BW-1:0] w_packed;
  reg  [1:0] width;
  reg  sign;
  reg  signed [7:0] scale;
  reg  deq_valid;
  wire signed [NCH*8-1:0] w_int8;
  wire w_valid;

  reg  [31:0] base_addr, offset;
  wire [31:0] eff_addr;
  wire [$clog2(NCH)-1:0] channel;

  mmu #(.BW(BW), .NCH(NCH)) dut (
    .clk(clk), .rst_n(rst_n),
    .w_packed(w_packed), .width(width), .sign(sign),
    .scale(scale), .deq_valid(deq_valid), .deq_ready(),
    .w_int8(w_int8), .w_valid(w_valid),
    .base_addr(base_addr), .offset(offset),
    .eff_addr(eff_addr), .channel(channel)
  );

  integer errs = 0;
  integer k;
  integer exp [0:NCH-1];

  task do_deq;
    integer d;
    begin
      deq_valid = 1;
      for (d = 0; d < 4; d = d + 1) @(posedge clk);   // plenty of margin
      deq_valid = 0;
      for (d = 0; d < 2; d = d + 1) @(posedge clk);
    end
  endtask

  initial begin
    $display("================ TB_MMU ================");
    deq_valid = 0; width = 2'd2; sign = 1; scale = 8'sd16;
    base_addr = 0; offset = 0;
    repeat (4) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    // ---- 1) 4-bit signed dequant, scale = 16 (identity scale) -----------
    w_packed = {4'b1100, 4'b0110, 4'b1110, 4'b0011, 4'b1000, 4'b0111, 4'b1011, 4'b0101};
    exp[0] =  5; exp[1] = -5; exp[2] =  7; exp[3] = -8;
    exp[4] =  3; exp[5] = -2; exp[6] =  6; exp[7] = -4;
    do_deq;
    for (k = 0; k < NCH; k = k + 1) begin
      if ($signed(w_int8[k*8 +: 8]) !== exp[k]) begin
        $display("FAIL  deq[%0d] got %0d exp %0d",
                 k, $signed(w_int8[k*8 +: 8]), exp[k]);
        errs = errs + 1;
      end else
        $display("PASS  deq[%0d] = %0d", k, exp[k]);
    end

    // ---- 2) 4-bit with scale 8 (values halved, arithmetic shift) --------
    scale = 8'sd8;
    exp[0] = 2; exp[1] = -3; exp[2] = 3; exp[3] = -4;   // -5*8>>4 = -3
    exp[4] = 1; exp[5] = -1; exp[6] = 3; exp[7] = -2;
    do_deq;
    for (k = 0; k < NCH; k = k + 1)
      if ($signed(w_int8[k*8 +: 8]) !== exp[k]) begin
        $display("FAIL  deq-s8[%0d] got %0d exp %0d",
                 k, $signed(w_int8[k*8 +: 8]), exp[k]);
        errs = errs + 1;
      end

    // ---- 3) 2-bit signed (mask 0x3), scale 16 ---------------------------
    // values packed into 4-bit slots (low 2 bits hold the 2-bit value):
    //   lanes: -2, 1, 0, -1, -2, 1, 0, -1
    width = 2'd0; scale = 8'sd16;
    w_packed = {4'b0011, 4'b0000, 4'b0001, 4'b0010, 4'b0011, 4'b0000, 4'b0001, 4'b0010};
    exp[0] = -2; exp[1] = 1; exp[2] = 0; exp[3] = -1;
    exp[4] = -2; exp[5] = 1; exp[6] = 0; exp[7] = -1;
    do_deq;
    for (k = 0; k < NCH; k = k + 1)
      if ($signed(w_int8[k*8 +: 8]) !== exp[k]) begin
        $display("FAIL  deq-2b[%0d] got %0d exp %0d",
                 k, $signed(w_int8[k*8 +: 8]), exp[k]);
        errs = errs + 1;
      end

    // ---- 4) address + channel partitioning ------------------------------
    base_addr = 32'h1000; offset = 32'h2B;
    #1;
    if (eff_addr !== 32'h102B) begin
      $display("FAIL  eff_addr = %h exp 102B", eff_addr);
      errs = errs + 1;
    end else
      $display("PASS  eff_addr = %h", eff_addr);
    if (channel !== (32'h102B % NCH)) begin
      $display("FAIL  channel = %0d exp %0d", channel, 32'h102B % NCH);
      errs = errs + 1;
    end else
      $display("PASS  channel = %0d", channel);

    $display("================ TB_MMU : %0d errors ================", errs);
    if (errs == 0) $display("ALL MMU TESTS PASSED");
    else           $display("MMU TESTS FAILED");
    $finish;
  end

endmodule
