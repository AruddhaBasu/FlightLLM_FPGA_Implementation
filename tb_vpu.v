// ============================================================================
//  FlightLLM -- tb_vpu.v
//  Unit test for the VPU (Configurable Sparse DSP chain):
//    1. dense dot product (both lanes, MM/MV path),
//    2. matrix-vector (MV) mode (single activation vector),
//    3. sparse-MUX steering: each DSP lane picks its activation by index,
//    4. 2:4 sparse + reduction node: chain splits, multiple partial outputs.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_vpu;

  localparam K     = `K;      // 4 groups
  localparam SPD   = `SPD;    // 2 DSPs / group
  localparam NLANE = `NLANE;  // 8 DSP lanes
  localparam SELW  = $clog2(`MUXW);

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg  signed [NLANE*`WW-1:0] w;
  reg  signed [`MUXW*`AW-1:0] pool_a, pool_b;
  reg  [NLANE*SELW-1:0] sel_a, sel_b;
  reg  mode;
  reg  [K-1:0] group_break;

  wire signed [`ACCW-1:0] out_a, out_b;
  wire signed [K*`ACCW-1:0] group_out_a, group_out_b;

  vpu #(.K(K), .SPD(SPD), .MUXW(`MUXW)) dut (
    .clk(clk), .rst_n(rst_n),
    .w(w), .pool_a(pool_a), .pool_b(pool_b),
    .sel_a(sel_a), .sel_b(sel_b),
    .mode(mode), .group_break(group_break),
    .out_a(out_a), .out_b(out_b),
    .group_out_a(group_out_a), .group_out_b(group_out_b)
  );

  integer errs = 0;
  integer i;

  task check;
    input integer got, exp;
    input [8*40-1:0] name;
    begin
      if (got !== exp) begin
        $display("FAIL  %0s : got %0d, expected %0d", name, got, exp);
        errs = errs + 1;
      end else
        $display("PASS  %0s = %0d", name, got);
    end
  endtask

  initial begin
    $display("================ TB_VPU ================");

    // ============ 1) dense dot product ====================================
    for (i = 0; i < NLANE; i = i + 1) begin
      w[i*`WW +: `WW]      = $signed(i+1);       // 1..8
      pool_a[i*`AW +: `AW] = $signed(2*i-8);     // -8,-6,..,6
      pool_b[i*`AW +: `AW] = $signed(3*i-12);    // -12,-9,..,9
    end
    mode = 0; group_break = 0; #20;
    // sum_{k=0..7} (k+1)*(2k-8)
    check(out_a, (-8)*1+(-6)*2+(-4)*3+(-2)*4+0*5+2*6+4*7+6*8, "dense out_a");
    // sum_{k=0..7} (k+1)*(3k-12)
    check(out_b, (-12)*1+(-9)*2+(-6)*3+(-3)*4+0*5+3*6+6*7+9*8, "dense out_b");

    // ============ 2) MV mode: lane B unused ===============================
    for (i = 0; i < NLANE; i = i + 1) pool_b[i*`AW +: `AW] = 0;
    #10;
    check(out_b, 0, "MV lane-B zero");
    check(out_a, (-8)*1+(-6)*2+(-4)*3+(-2)*4+0*5+2*6+4*7+6*8, "MV out_a");

    // ============ 3) sparse-MUX steering ==================================
    // Each DSP lane l multiplies w[l] by pool_a[sel_a[l]] where sel is a
    // non-trivial permutation (l*3 mod 8).  Demonstrates the sparse MUX
    // fetching an arbitrary activation by index.
    for (i = 0; i < NLANE; i = i + 1) begin
      sel_a[i*SELW +: SELW] = (i*3) % `MUXW;
      sel_b[i*SELW +: SELW] = (i*5) % `MUXW;
      w[i*`WW +: `WW]       = $signed(i+1);
    end
    for (i = 0; i < `MUXW; i = i + 1) begin
      pool_a[i*`AW +: `AW] = $signed(i-4);   // -4..3
      pool_b[i*`AW +: `AW] = $signed(i);     // 0..7
    end
    mode = 1; group_break = 0; #10;
    check(out_a, 1*((0*3)%8-4)+2*((1*3)%8-4)+3*((2*3)%8-4)+4*((3*3)%8-4)
               +5*((4*3)%8-4)+6*((5*3)%8-4)+7*((6*3)%8-4)+8*((7*3)%8-4),
          "sparse-MUX out_a (perm)");
    check(out_b, 1*((0*5)%8)+2*((1*5)%8)+3*((2*5)%8)+4*((3*5)%8)
               +5*((4*5)%8)+6*((5*5)%8)+7*((6*5)%8)+8*((7*5)%8),
          "sparse-MUX out_b (perm)");

    // ============ 4) 2:4 sparse + reduction node ==========================
    // 2:4 sparsity: within each block of 4 lanes, lanes %4==1 and %4==3 are
    // pruned to zero.  Block0 = lanes 0..3, block1 = lanes 4..7.
    for (i = 0; i < NLANE; i = i + 1)
      w[i*`WW +: `WW] = ((i%4==1) || (i%4==3)) ? 8'sd0 : $signed(i+1);

    for (i = 0; i < `MUXW; i = i + 1) pool_a[i*`AW +: `AW] = $signed(2*i-8);
    for (i = 0; i < NLANE; i = i + 1) sel_a[i*SELW +: SELW] = i;

    mode = 1;
    // Break the chain after group 1 (i.e. after 4 lanes) => two sub-chains:
    //   sub-chain 0 = groups 0,1 (lanes 0..3) -> group_out[1]
    //   sub-chain 1 = groups 2,3 (lanes 4..7) -> out_a
    group_break = 4'b0010; #10;

    check($signed(group_out_a[1*`ACCW +: `ACCW]),
          (-8)*1 + 0*(-6) + (-4)*3 + 0*(-2),          // w0*a0 + w2*a2
          "2:4 block0 out (lanes 0..3)");
    // lanes 4..7: w4=5*a4(0) + w5=0 + w6=7*a6(4) + w7=0  => 28
    check($signed(out_a), 28, "2:4 block1 out (lanes 4..7)");

    // Combined sparse result = block0 + block1 = -20 + 28 = 8
    check($signed(group_out_a[1*`ACCW +: `ACCW]) + $signed(out_a), 8,
          "2:4 combined sparse result");

    #20;
    $display("================ TB_VPU : %0d errors ================", errs);
    if (errs == 0) $display("ALL VPU TESTS PASSED");
    else           $display("VPU TESTS FAILED");
    $finish;
  end

endmodule
