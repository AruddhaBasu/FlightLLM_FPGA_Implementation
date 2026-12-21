`timescale 1ns/1ps
`include "defs.vh"
// ============================================================================
//  FlightLLM -- tb_sfu_equiv.v
//  Equivalence check: the sequenced SFU (rtl/sfu.v, bit-serial divider and
//  square root) against the original combinational SFU (tb/ref/sfu_comb_ref.v)
//  on random inputs for every SFU operation.  Inputs are kept in the range where
//  the original exp-LUT index does not wrap (differences < 16.0); outside it the
//  new unit saturates the index, which is the intended behaviour.
// ============================================================================
// ============================================================================
//  FlightLLM -- tb_sfu_pipe.v
//  Equivalence: the pipelined SFU (rtl/sfu_pipe.v: sigmoid tables + div_pipe)
//  against the original combinational SFU (tb/ref/sfu_comb_ref.v), on random
//  inputs for every operation.  Inputs stay in the range where the original
//  exp-LUT index does not wrap; outside it the new unit saturates on purpose.
// ============================================================================
module tb_sfu_pipe;
  localparam DIM = `DIM_V;
  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;
  reg [2:0] op; reg start;
  reg signed [DIM*16-1:0] in_a, in_b;
  reg signed [15:0] gamma, beta;
  wire done_n, done_r; wire signed [DIM*16-1:0] out_n, out_r;
  sfu_comb_ref #(.DIM(DIM)) ref_u (.clk(clk), .rst_n(rst_n), .op(op), .start(start),
    .in_a(in_a), .in_b(in_b), .gamma(gamma), .beta(beta), .done(done_n), .out(out_n));
  sfu_pipe #(.DIM(DIM)) new_u (.clk(clk), .rst_n(rst_n), .op(op), .start(start),
    .in_a(in_a), .in_b(in_b), .gamma(gamma), .beta(beta), .done(done_r), .out(out_r));
  integer t, errs, k, tries, opi, nops;
  reg [2:0] opl [0:4];
  task run_both; input [2:0] o; begin
      op = o; start = 1; @(posedge clk); start = 0;
      // wait for each side's done pulse independently
      tries = 0;
      while ((!done_n || !done_r) && tries < 5000) begin
        @(posedge clk); tries = tries + 1;
        if (done_n) ; // latch
      end
  end endtask
  integer got_n, got_r;
  reg signed [DIM*16-1:0] lat_n, lat_r;
  initial begin
    errs = 0; start = 0; op = 0; in_a = 0; in_b = 0; gamma = 256; beta = 0;
    opl[0]=0; opl[1]=1; opl[2]=2; opl[3]=3; opl[4]=4;
    repeat (3) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);
    for (t = 0; t < 400; t = t + 1) begin
      for (k = 0; k < DIM; k = k + 1) begin
        in_a[k*16 +: 16] = ($urandom % 4000) - 2000;   // differences < 16.0: no LUT index wrap in the original
        in_b[k*16 +: 16] = ($urandom % 4096) - 2048;
      end
      gamma = ($urandom % 512) - 256; beta = ($urandom % 512) - 256;
      opi = t % 5;
      // reset both units between trials so state is identical
      rst_n = 0; @(posedge clk); rst_n = 1; @(posedge clk);
      op = opl[opi]; start = 1;
      got_n = 0; got_r = 0; tries = 0;
      while ((!got_n || !got_r) && tries < 5000) begin
        @(posedge clk); #1; start = 0; tries = tries + 1;
        if (done_n && !got_n) begin got_n = 1; lat_n = out_n; end
        if (done_r && !got_r) begin got_r = 1; lat_r = out_r; end
      end
      if (!(got_n && got_r)) begin
        $display("FAIL trial %0d op %0d: no done (ref=%0d new=%0d state_new=%0d)",
                 t, opi, got_n, got_r, new_u.state);
        errs = errs + 1;
      end else if (lat_n !== lat_r) begin
        errs = errs + 1;
        if (errs < 6) $display("MISMATCH trial %0d op %0d: ref=%h new=%h", t, opi, lat_n, lat_r);
      end
    end
    if ($test$plusargs("vcd")) ;
    $display("SFU(pipe) equivalence: 400 random trials x 5 ops (sigmoid/exp/divide/sqrt paths), %0d mismatches", errs);
    if (errs == 0) $display("EQUIVALENT (sfu_pipe): new SFU is bit-identical to the combinational reference");
    $finish;
  end
endmodule
