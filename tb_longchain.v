// ============================================================================
//  FlightLLM -- tb_longchain.v
//  Long CSD-chain verification (K = 8 DSP groups = 16 packed DSP48s) with the
//  Overflow Adjust Unit active (OAU boundary every 8 DSP48s).
//    1. worst-case INT8 inputs: a 16-term sum that overflows an 18-bit lane,
//       including the exact 8-term segment edge (2^17) that the OAU must alias.
//    2. random dense data (both lanes), every reduction-node output checked.
//    3. random sub-chain breaks (Z-MUX): RN sums restart at each break.
//    4. random sparse indices (sparse MUX) over the 16-element activation vector.
//  The naive (no-OAU) 18-bit accumulator result is also printed for case 1 to
//  show why the OAU is needed.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_longchain;

  localparam K     = 8;
  localparam SPD   = `SPD;
  localparam NLANE = K*SPD;          // 16
  localparam MUXW  = `MUXW;          // 8
  localparam SELW  = $clog2(MUXW);
  localparam ACCW  = `ACCW;

  reg  signed [NLANE*`WW-1:0] w;
  reg  signed [NLANE*`AW-1:0] pool_a, pool_b;
  reg  [NLANE*SELW-1:0] sel_a, sel_b;
  reg  mode;
  reg  [K-1:0] group_break;
  wire signed [ACCW-1:0] out_a, out_b;
  wire signed [K*ACCW-1:0] group_out_a, group_out_b;

  vpu #(.K(K), .SPD(SPD), .MUXW(MUXW)) dut (
    .clk(1'b0), .rst_n(1'b1),
    .w(w), .pool_a(pool_a), .pool_b(pool_b),
    .sel_a(sel_a), .sel_b(sel_b),
    .mode(mode), .group_break(group_break),
    .out_a(out_a), .out_b(out_b),
    .group_out_a(group_out_a), .group_out_b(group_out_b)
  );

  integer errs = 0, t, i, g, l, s, seed, npass;
  integer ref_rn_a [0:K-1];
  integer ref_rn_b [0:K-1];
  integer run_a, run_b, prod_a, prod_b, idx, naive;
  integer wl [0:NLANE-1];
  integer xa [0:NLANE-1];
  integer xb [0:NLANE-1];

  // reduction-node reference: running sums restart after each group_break bit
  task ref_compute;
    begin
      run_a = 0; run_b = 0;
      for (g = 0; g < K; g = g + 1) begin
        if (g > 0 && group_break[g-1]) begin run_a = 0; run_b = 0; end
        for (s = 0; s < SPD; s = s + 1) begin
          l = g*SPD + s;
          run_a = run_a + wl[l] * xa[l];
          run_b = run_b + wl[l] * xb[l];
        end
        ref_rn_a[g] = run_a;
        ref_rn_b[g] = run_b;
      end
    end
  endtask

  task check_all;
    input [8*24-1:0] tag;
    integer bad;
    begin
      #2;
      bad = 0;
      for (g = 0; g < K; g = g + 1) begin
        if ($signed(group_out_a[g*ACCW +: ACCW]) !== ref_rn_a[g]) bad = bad + 1;
        if ($signed(group_out_b[g*ACCW +: ACCW]) !== ref_rn_b[g]) bad = bad + 1;
      end
      if ($signed(out_a) !== ref_rn_a[K-1]) bad = bad + 1;
      if ($signed(out_b) !== ref_rn_b[K-1]) bad = bad + 1;
      if (bad != 0) begin
        errs = errs + 1;
        if (errs <= 10)
          $display("FAIL  %0s : out_a=%0d (exp %0d) out_b=%0d (exp %0d)",
                   tag, $signed(out_a), ref_rn_a[K-1], $signed(out_b), ref_rn_b[K-1]);
      end
    end
  endtask

  // draw a random INT8 value, biased toward the extreme codes
  function integer rnd8;
    input integer dummy;
    integer r;
    begin
      r = $urandom % 4;
      if (r == 0)      rnd8 = -128;
      else if (r == 1) rnd8 = 127;
      else             rnd8 = ($urandom % 256) - 128;
    end
  endfunction

  task pack_w;
    begin
      for (l = 0; l < NLANE; l = l + 1)
        w[l*`WW +: `WW] = wl[l];
    end
  endtask

  task pack_act;
    begin
      for (l = 0; l < NLANE; l = l + 1) begin
        pool_a[l*`AW +: `AW] = xa[l];
        pool_b[l*`AW +: `AW] = xb[l];
      end
    end
  endtask

  initial begin
    $display("================ TB_LONGCHAIN (K=%0d, %0d DSP48, OAU every 8) ================", K, NLANE);
    if ($test$plusargs("vcd")) begin
      $dumpfile("sim/tb_longchain.vcd"); $dumpvars(0, tb_longchain);
    end

    // ---------- 1) worst-case overflow -------------------------------------
    for (l = 0; l < NLANE; l = l + 1) begin
      wl[l] = -128; xa[l] = -128; xb[l] = -128;
    end
    mode = 0; group_break = 0; sel_a = 0; sel_b = 0;
    pack_w; pack_act;
    ref_compute;
    #2;
    naive = 16*16384;  naive = naive & 262143;            // 18-bit wrap
    if (naive >= 131072) naive = naive - 262144;
    $display("INFO  naive 18-bit accumulator would return %0d; exact = %0d", naive, 16*16384);
    check_all("worst-case 16x(-128)^2");
    $display("%s  worst-case: out_a=%0d out_b=%0d  group3(8-DSP segment edge)=%0d",
             (errs==0) ? "PASS" : "FAIL", $signed(out_a), $signed(out_b),
             $signed(group_out_a[3*ACCW +: ACCW]));

    // ---------- 2) random dense data --------------------------------------
    npass = 300;
    for (t = 0; t < npass; t = t + 1) begin
      for (l = 0; l < NLANE; l = l + 1) begin
        wl[l] = rnd8(0); xa[l] = rnd8(0); xb[l] = rnd8(0);
      end
      mode = 0; group_break = 0; sel_a = 0; sel_b = 0;
      pack_w; pack_act;
      ref_compute;
      check_all("dense random");
    end
    $display("PASS  dense random: %0d trials (both lanes, all 8 RN outputs)", npass);

    // ---------- 2b) overflow stress: operands drawn from {-128, 127} -------
    for (t = 0; t < 300; t = t + 1) begin
      for (l = 0; l < NLANE; l = l + 1) begin
        wl[l] = ($urandom % 2) ? -128 : 127;
        xa[l] = ($urandom % 2) ? -128 : 127;
        xb[l] = ($urandom % 2) ? -128 : 127;
      end
      mode = 0; group_break = 0; sel_a = 0; sel_b = 0;
      pack_w; pack_act;
      ref_compute;
      check_all("overflow stress");
    end
    $display("PASS  overflow stress: 300 trials, operands in {-128,127}");

    // ---------- 3) random sub-chain breaks ----------------------------------
    for (t = 0; t < 200; t = t + 1) begin
      for (l = 0; l < NLANE; l = l + 1) begin
        wl[l] = rnd8(0); xa[l] = rnd8(0); xb[l] = rnd8(0);
      end
      group_break = $urandom;
      mode = 0; sel_a = 0; sel_b = 0;
      pack_w; pack_act;
      ref_compute;
      check_all("random breaks");
    end
    $display("PASS  random sub-chain breaks: 200 trials");

    // ---------- 4) random sparse indices (SpMV over 16-element vector) -----
    for (t = 0; t < 200; t = t + 1) begin
      for (l = 0; l < NLANE; l = l + 1) begin
        wl[l] = rnd8(0); xa[l] = rnd8(0); xb[l] = rnd8(0);
        idx = $urandom % MUXW;
        sel_a[l*SELW +: SELW] = idx;
        // lane-B uses its own index
        idx = $urandom % MUXW;
        sel_b[l*SELW +: SELW] = idx;
      end
      group_break = 0; mode = 1;
      pack_w;
      // pool entries are the activations (per block of MUXW)
      for (l = 0; l < NLANE; l = l + 1) begin
        pool_a[l*`AW +: `AW] = xa[l];
        pool_b[l*`AW +: `AW] = xb[l];
      end
      // reference: lane l multiplies its weight by pool[block(l)*MUXW + sel[l]]
      for (l = 0; l < NLANE; l = l + 1) begin
        idx = (l / MUXW) * MUXW + sel_a[l*SELW +: SELW];
        xa[l] = $signed(pool_a[idx*`AW +: `AW]);
        idx = (l / MUXW) * MUXW + sel_b[l*SELW +: SELW];
        xb[l] = $signed(pool_b[idx*`AW +: `AW]);
      end
      ref_compute;
      check_all("sparse random");
    end
    $display("PASS  sparse-index random: 200 trials over the 16-element vector");

    $display("================ TB_LONGCHAIN : %0d errors ================", errs);
    if (errs == 0) $display("ALL LONGCHAIN TESTS PASSED");
    else           $display("LONGCHAIN TESTS FAILED");
    $finish;
  end

endmodule
