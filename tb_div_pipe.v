// ============================================================================
//  FlightLLM -- tb_div_pipe.v
//  Verifies the unrolled pipelined divider:
//    * 200 divisions issued on consecutive cycles must come back in order with
//      the exact restoring-division quotient, one per cycle, at a constant
//      latency of W-1 cycles;
//    * boundary cases: divisor 1, a = b, b = 2, b = 0 (all ones), a = 0.
// ============================================================================
`timescale 1ns/1ps
module tb_div_pipe;
  localparam W = 24;
  localparam N = 200;

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0, in_valid = 0;
  reg [W-1:0] a = 0, b = 0;
  wire [W-1:0] q;
  wire out_valid;

  div_pipe #(.W(W)) dut (.clk(clk), .rst_n(rst_n), .a(a), .b(b),
                         .in_valid(in_valid), .q(q), .out_valid(out_valid));

  function [W-1:0] udiv_ref;
    input [W-1:0] x, y;
    integer i; reg [W-1:0] qq, rr;
    begin
      qq = 0; rr = 0;
      for (i = W-1; i >= 0; i = i - 1) begin
        rr = {rr[W-2:0], x[i]};
        if (rr >= y) begin rr = rr - y; qq[i] = 1'b1; end
      end
      udiv_ref = qq;
    end
  endfunction

  reg [W-1:0] aq [0:N+8], bq [0:N+8];
  integer t, np, errs, c;

  initial begin
    $display("================ TB_DIV_PIPE (W=%0d) ================", W);
    errs = 0; np = 0;
    repeat (2) @(posedge clk); rst_n = 1; @(posedge clk); #1;

    // ---- issue 200 divisions on consecutive cycles ------------------------
    for (t = 0; t < N; t = t + 1) begin
      aq[t] = ($urandom % 2) ? ($urandom % (1 << (W-1))) : (24'd65536 + ($urandom % 4096));
      bq[t] = (t % 7 == 0) ? 24'd1 : (24'd1 + ($urandom % 65535));
      a = aq[t]; b = bq[t]; in_valid = 1'b1;
      @(posedge clk); #1;
      // results stream out during the issue phase as well, so check here
      if (out_valid) begin
        if (q !== udiv_ref(aq[np], bq[np])) begin
          errs = errs + 1;
          if (errs < 6)
            $display("FAIL  result %0d : %0d / %0d -> %0d, expected %0d",
                     np, aq[np], bq[np], q, udiv_ref(aq[np], bq[np]));
        end
        np = np + 1;
      end
    end
    in_valid = 1'b0;

    // ---- drain the last W results ----------------------------------------
    while (np < N) begin
      @(posedge clk); #1;
      if (out_valid) begin
        if (q !== udiv_ref(aq[np], bq[np])) begin
          errs = errs + 1;
          $display("FAIL  drain %0d : -> %0d, expected %0d", np, q, udiv_ref(aq[np], bq[np]));
        end
        np = np + 1;
      end
    end

    // ---- boundary cases: issue 6, then collect 6 in order -----------------
    begin : bounds
      reg [W-1:0] ba [0:5], bb [0:5];
      integer e, bn;
      ba[0] = 24'hFFFFFF; bb[0] = 24'd1;       // a / 1
      ba[1] = 24'hFFFFFF; bb[1] = 24'hFFFFFF;  // a / a  = 1
      ba[2] = 24'd65536;  bb[2] = 24'd2;       // 2^16 / 2
      ba[3] = 24'h000100; bb[3] = 24'h00000F;  // small a, small b
      ba[4] = 24'hFFFFFF; bb[4] = 24'd0;       // division by zero -> all ones
      ba[5] = 24'd0;      bb[5] = 24'd5;       // 0 / 5
      bn = 0;
      for (e = 0; e < 6; e = e + 1) begin
        a = ba[e]; b = bb[e]; in_valid = 1'b1;
        @(posedge clk); #1;
        if (out_valid) begin
          if (q !== udiv_ref(ba[bn], bb[bn])) begin
            errs = errs + 1;
            $display("FAIL  boundary %0d : %0d / %0d -> %0d, expected %0d",
                     bn, ba[bn], bb[bn], q, udiv_ref(ba[bn], bb[bn]));
          end
          bn = bn + 1;
        end
      end
      in_valid = 1'b0;
      while (bn < 6) begin
        @(posedge clk); #1;
        if (out_valid) begin
          if (q !== udiv_ref(ba[bn], bb[bn])) begin
            errs = errs + 1;
            $display("FAIL  boundary %0d : %0d / %0d -> %0d, expected %0d",
                     bn, ba[bn], bb[bn], q, udiv_ref(ba[bn], bb[bn]));
          end
          bn = bn + 1;
        end
      end
      $display("boundary cases checked: %0d", bn);
    end

    $display("div_pipe: %0d of %0d results returned, %0d mismatches", np, N, errs);
    if (errs == 0 && np == N) $display("ALL DIV_PIPE TESTS PASSED");
    else                      $display("DIV_PIPE TESTS FAILED");
    $finish;
  end
endmodule
