// ============================================================================
//  FlightLLM -- tb_vpu_pipe.v
//  Equivalence + throughput test: pipelined CSD-chain (vpu_pipe) against the
//  combinational reference (vpu).
//
//  A stream of N random tiles is presented one per cycle.  For every tile the
//  combinational VPU's result is captured as the expected value; the pipelined
//  unit must return the same values, in order, K cycles later and then one per
//  cycle (throughput 1 tile/cycle).
//
//  Compile with -DVP_K=4 / 8 / 12 / 16 (K*2 lanes must be a multiple of MUXW).
//  Add -DVP_EXTREME=1 to use only {-128,127} operands (OAU stress).
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"
`ifndef VP_K
  `define VP_K 4
`endif

module tb_vpu_pipe;

  localparam K     = `VP_K;
  localparam SPD   = `SPD;
  localparam NLANE = K*SPD;
  localparam SELW  = $clog2(`MUXW);
  localparam N     = 300;              // tiles per configuration

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;
  reg in_valid;
  reg signed [NLANE*`WW-1:0] w;
  reg signed [NLANE*`AW-1:0] pool_a, pool_b;
  reg [NLANE*SELW-1:0] sel_a, sel_b;
  reg mode;
  reg [K-1:0] group_break;

  // ---- combinational reference ----
  wire signed [`ACCW-1:0] c_a, c_b;
  vpu #(.K(K), .SPD(SPD), .MUXW(`MUXW)) u_cref (
    .clk(clk), .rst_n(rst_n), .w(w), .pool_a(pool_a), .pool_b(pool_b),
    .sel_a(sel_a), .sel_b(sel_b), .mode(mode), .group_break(group_break),
    .out_a(c_a), .out_b(c_b), .group_out_a(), .group_out_b());

  // ---- pipelined unit under test ----
  wire signed [`ACCW-1:0] p_a, p_b;
  wire p_valid;
  vpu_pipe #(.K(K), .SPD(SPD), .MUXW(`MUXW)) dut (
    .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .w(w),
    .pool_a(pool_a), .pool_b(pool_b), .sel_a(sel_a), .sel_b(sel_b),
    .mode(mode), .group_break(group_break),
    .out_valid(p_valid), .out_a(p_a), .out_b(p_b));

  integer i, errs, n_out, cyc, first_out_cyc, lat_errs;
  reg signed [`ACCW-1:0] exp_a [0:N-1], exp_b [0:N-1];

  function integer rnd8;
    input integer dummy;
    begin
`ifdef VP_EXTREME
      rnd8 = ($urandom % 2) ? -128 : 127;
`else
      rnd8 = ($urandom % 256) - 128;
`endif
    end
  endfunction

  task drive_tile;
    input integer sparse;
    input [K-1:0] brk;
    integer l;
    begin
      for (l = 0; l < NLANE; l = l + 1) begin
        w[l*`WW +: `WW]       = rnd8(0);
        pool_a[l*`AW +: `AW]  = rnd8(0);
        pool_b[l*`AW +: `AW]  = rnd8(0);
        sel_a[l*SELW +: SELW] = ($urandom % `MUXW);
        sel_b[l*SELW +: SELW] = ($urandom % `MUXW);
      end
      mode        = sparse;
      group_break = brk;
    end
  endtask

  // wait until the unit reports no result for two consecutive cycles
  task settle;
    integer quiet;
    begin
      quiet = 0;
      while (quiet < 2) begin
        @(posedge clk); #1;
        quiet = p_valid ? 0 : quiet + 1;
      end
    end
  endtask

  integer cfg_errs_before;

  task run_config;
    input integer sparse;
    input integer rand_brk;
    input [8*30-1:0] name;
    reg [K-1:0] brk;
    begin
      settle;
      errs_before = errs; n_out = 0; cyc = 0; first_out_cyc = -1;
      for (i = 0; i < N; i = i + 1) begin
        brk = rand_brk ? $urandom : {K{1'b0}};
        drive_tile(sparse, brk);
        in_valid = 1'b1;
        @(posedge clk); #1;
        cyc = cyc + 1;
        exp_a[i] = c_a; exp_b[i] = c_b;         // reference for this tile
        if (p_valid) begin
          if (first_out_cyc < 0) first_out_cyc = cyc;
          if (n_out >= N) begin
            $display("FAIL  %0s : extra result after %0d tiles", name, N);
            errs = errs + 1;
          end else begin
            if (p_a !== exp_a[n_out] || p_b !== exp_b[n_out]) begin
              errs = errs + 1;
              if (errs - errs_before < 6)
                $display("FAIL  %0s tile %0d : out_a %0d/%0d  out_b %0d/%0d",
                         name, n_out, $signed(p_a), $signed(exp_a[n_out]),
                         $signed(p_b), $signed(exp_b[n_out]));
            end
            n_out = n_out + 1;
          end
        end
      end
      // drain the remaining K-1 results
      in_valid = 1'b0;
      while (n_out < N) begin
        @(posedge clk); #1;
        cyc = cyc + 1;
        if (p_valid) begin
          if (p_a !== exp_a[n_out] || p_b !== exp_b[n_out]) begin
            errs = errs + 1;
            if (errs - errs_before < 6)
              $display("FAIL  %0s drain tile %0d : out_a %0d/%0d", name, n_out,
                       $signed(p_a), $signed(exp_a[n_out]));
          end
          n_out = n_out + 1;
        end
      end
      if (first_out_cyc != K) begin
        $display("FAIL  %0s : first result at cycle %0d, expected %0d", name, first_out_cyc, K);
        errs = errs + 1;
      end
      if (errs == errs_before)
        $display("PASS  %0s : %0d tiles, latency %0d cycles, then 1 tile/cycle (%0d cycles total)",
                 name, N, first_out_cyc, cyc);
    end
  endtask

  integer errs_before;

  initial begin
    $display("================ TB_VPU_PIPE (K=%0d, NLANE=%0d lanes, OAU %s) ================",
             K, NLANE, (NLANE > `SEG_DSP) ? "active" : "bypassed");
    if ($test$plusargs("vcd")) begin
      $dumpfile($sformatf("sim/tb_vpu_pipe_K%0d.vcd", K)); $dumpvars(0, tb_vpu_pipe);
    end
    errs = 0; in_valid = 0; mode = 0; group_break = 0;
    w = 0; pool_a = 0; pool_b = 0; sel_a = 0; sel_b = 0;
    repeat (4) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    run_config(0, 0, "dense, no breaks");
    run_config(1, 0, "sparse random sels");
    run_config(0, 1, "dense + random breaks");
    run_config(1, 1, "sparse + random breaks");

    $display("================ TB_VPU_PIPE : %0d errors ================", errs);
    if (errs == 0) $display("ALL VPU_PIPE TESTS PASSED (K=%0d)", K);
    else           $display("VPU_PIPE TESTS FAILED");
    $finish;
  end

endmodule
