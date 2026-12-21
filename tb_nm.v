// ============================================================================
//  FlightLLM -- tb_nm.v  (full N:M sparsity coverage)
// ----------------------------------------------------------------------------
//  Sweeps EVERY N:M structured-sparsity pattern whose block size M fits the
//  sparse-MUX width MUXW (M = 2, 4, ... , MUXW) and every density N = 1..M.
//  For each pattern, random weight rows are pruned to N nonzeros per block of
//  M, compressed into the VPU lanes (one nonzero per lane, sparse index = the
//  position inside the MUX block), and the accumulated VPU output over a
//  64-element vector is compared to the dense reference of the pruned row.
//
//  Run with MUXW=8 (default: patterns 2:2 ... 8:8) and with MUXW=16
//  (`iverilog -DNM_MUXW=16`: patterns up to 16:16).
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"
`ifndef NM_MUXW
  `define NM_MUXW 8
`endif

module tb_nm;

  localparam MUXW  = `NM_MUXW;
  localparam K     = 8;
  localparam SPD   = `SPD;
  localparam NLANE = K*SPD;                 // 16 lanes
  localparam NB    = NLANE / MUXW;          // MUX blocks per pass
  localparam SELW  = $clog2(MUXW);
  localparam D     = 64;                    // reduction length of the test row
  localparam AW    = `AW;
  localparam WW    = `WW;
  localparam ACCW  = `ACCW;

  reg clk = 0; always #5 clk = ~clk;

  reg  signed [NLANE*WW-1:0] w;
  reg  signed [NLANE*AW-1:0] pool_a, pool_b;
  reg  [NLANE*SELW-1:0] sel_a, sel_b;
  reg  mode;
  reg  [K-1:0] group_break;
  wire signed [ACCW-1:0] out_a, out_b;
  wire signed [K*ACCW-1:0] group_out_a, group_out_b;

  vpu #(.K(K), .SPD(SPD), .MUXW(MUXW)) dut (
    .clk(clk), .rst_n(1'b1),
    .w(w), .pool_a(pool_a), .pool_b(pool_b),
    .sel_a(sel_a), .sel_b(sel_b),
    .mode(mode), .group_break(group_break),
    .out_a(out_a), .out_b(out_b),
    .group_out_a(group_out_a), .group_out_b(group_out_b)
  );

  integer xa [0:D-1];
  integer xb [0:D-1];
  integer W  [0:D-1];
  reg     keep [0:D-1];

  integer M, N, trial, q, b, e, g, p, l, pidx, lane, cnt, r;
  integer ea, eb, sa, sb, errs, pat_fail, total_pats, total_trials;
  integer r_ok;

  initial begin
    $display("================ TB_NM (MUXW=%0d, %0d lanes) ================", MUXW, NLANE);
    if ($test$plusargs("vcd")) begin
      $dumpfile("sim/tb_nm.vcd"); $dumpvars(0, tb_nm);
    end
    errs = 0; total_pats = 0; total_trials = 0;
    mode = 1; group_break = 0; w = 0; pool_a = 0; pool_b = 0; sel_a = 0; sel_b = 0;
    #5;

    for (M = 2; M <= MUXW; M = M * 2) begin
      for (N = 1; N <= M; N = N + 1) begin
        pat_fail = 0;
        for (trial = 0; trial < 20; trial = trial + 1) begin
          // ---- random activations and dense weight row --------------------
          for (p = 0; p < D; p = p + 1) begin
            xa[p] = ($urandom % 256) - 128;
            xb[p] = ($urandom % 256) - 128;
            W[p]  = ($urandom % 256) - 128;
          end
          // ---- N:M mask: exactly N nonzeros in every block of M -----------
          for (g = 0; g < D / M; g = g + 1) begin
            for (p = 0; p < M; p = p + 1) keep[g*M + p] = 1'b0;
            cnt = 0;
            while (cnt < N) begin
              r = $urandom % M;
              if (!keep[g*M + r]) begin keep[g*M + r] = 1'b1; cnt = cnt + 1; end
            end
          end
          // ---- dense reference of the pruned row --------------------------
          ea = 0; eb = 0;
          for (p = 0; p < D; p = p + 1) begin
            if (!keep[p]) W[p] = 0;
            ea = ea + W[p] * xa[p];
            eb = eb + W[p] * xb[p];
          end
          // ---- run the VPU over D/NLANE passes ----------------------------
          sa = 0; sb = 0;
          for (q = 0; q < D / NLANE; q = q + 1) begin
            for (l = 0; l < NLANE; l = l + 1) begin
              w[l*WW +: WW] = 0;
              sel_a[l*SELW +: SELW] = 0;
              sel_b[l*SELW +: SELW] = 0;
              pool_a[l*AW +: AW] = xa[q*NLANE + l];
              pool_b[l*AW +: AW] = xb[q*NLANE + l];
            end
            // compress the nonzeros of each MUX block into that block's lanes
            for (b = 0; b < NB; b = b + 1) begin
              cnt = 0;
              for (e = 0; e < MUXW; e = e + 1) begin
                pidx = q*NLANE + b*MUXW + e;
                if (keep[pidx]) begin
                  lane = b*MUXW + cnt;
                  w[lane*WW +: WW]          = W[pidx];
                  sel_a[lane*SELW +: SELW]  = e;
                  sel_b[lane*SELW +: SELW]  = e;
                  cnt = cnt + 1;
                end
              end
            end
            #2;
            sa = sa + $signed(out_a);
            sb = sb + $signed(out_b);
            #3;
          end
          total_trials = total_trials + 1;
          if (sa != ea || sb != eb) begin
            pat_fail = pat_fail + 1;
            errs = errs + 1;
            if (errs <= 10)
              $display("FAIL  N:M=%0d:%0d trial %0d : out_a=%0d exp %0d  out_b=%0d exp %0d",
                       N, M, trial, sa, ea, sb, eb);
          end
        end
        total_pats = total_pats + 1;
        if (pat_fail == 0)
          $display("PASS  %0d:%0d  (20 random rows, %0d-element reduction, 2 lanes)", N, M, D);
        else
          $display("FAIL  %0d:%0d  %0d/20 rows mismatched", N, M, pat_fail);
      end
    end

    $display("================ TB_NM : %0d patterns, %0d rows, %0d errors ================",
             total_pats, total_trials, errs);
    if (errs == 0) $display("ALL NM TESTS PASSED (MUXW=%0d)", MUXW);
    else           $display("NM TESTS FAILED");
    $finish;
  end

endmodule
