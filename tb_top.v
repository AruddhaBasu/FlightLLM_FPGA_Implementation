// ============================================================================
//  FlightLLM -- tb_top.v  (end-to-end system test)
// ----------------------------------------------------------------------------
//  Runs a decode-stage inference step through the full accelerator hierarchy
//  (task scheduler + memory controller + computing core), exercising the
//  complete ISA and the "always-on-chip decode" dataflow:
//
//      LD  weights   (HBM -> MMU dequant -> weight buffer)
//      LD  activations
//      MV  projection  c = x W^T   (MPE, GEMV)
//      MISC SiLU       (SFU, on-chip, no HBM round-trip)
//      ST  result      (global buffer -> HBM)
//      SYS
//
//  The SiLU reference replicates the SFU's Q8.8 exp-LUT arithmetic so the
//  check is exact.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_top;

  localparam N_J   = `N_J;     // 4
  localparam DIM_K = `DIM_K;   // 8

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg host_start;
  wire host_done;

  reg [63:0] prog_data;
  reg prog_we;
  reg [3:0] prog_addr;

  reg [31:0]  pre_addr;
  reg [255:0] pre_data;
  reg pre_region, pre_we;

  flightllm_top #(.CORE_NUM(1)) u_top (
    .clk(clk), .rst_n(rst_n),
    .host_start(host_start), .host_done(host_done),
    .prog_data(prog_data), .prog_we(prog_we), .prog_addr(prog_addr),
    .pre_addr(pre_addr), .pre_data(pre_data), .pre_region(pre_region), .pre_we(pre_we)
  );

  // ---------------- SiLU reference (mirrors sfu.v) ------------------------
  reg signed [15:0] lut [0:255];
  integer li;
  initial $readmemh("rtl/exp_lut.mem", lut);

  function [31:0] ref_udiv;
    input [31:0] a, b;
    integer i; reg [31:0] q, r;
    begin
      q = 0; r = 0;
      for (i = 31; i >= 0; i = i - 1) begin
        r = {r[30:0], a[i]};
        if (r >= b) begin r = r - b; q[i] = 1'b1; end
      end
      ref_udiv = q;
    end
  endfunction

  function signed [15:0] ref_expf;
    input signed [15:0] x;
    integer ix;
    begin
      ix = -x;
      ix = ix >> 4;
      if (ix > 255) ix = 255;
      ref_expf = lut[ix];
    end
  endfunction

  function signed [15:0] ref_sigmoid;
    input signed [15:0] x;
    reg signed [15:0] e;
    begin
      if (x >= 0) begin
        e = ref_expf(-x);
        ref_sigmoid = ref_udiv(32'd65536, 32'd256 + e);
      end else begin
        e = ref_expf(x);
        ref_sigmoid = ref_udiv(32'd256 * e, 32'd256 + e);
      end
    end
  endfunction

  function signed [15:0] ref_silu;
    input signed [15:0] x;
    reg signed [31:0] xw, sw, p;
    begin
      xw = x; sw = ref_sigmoid(x); p = xw * sw;
      ref_silu = p >>> 8;
    end
  endfunction

  // ---------------- helpers ------------------------------------------------
  integer errs, j, k, timeout;
  reg [255:0] got, wmem, amem;
  integer g;

  function [63:0] mk;
    input [3:0] op; input [31:0] addr; input [7:0] tid; input [7:0] param;
    begin
      mk = {4'b0, op, addr, tid, param, 8'b0};
    end
  endfunction

  task preload;
    input [31:0] a; input [255:0] d;
    begin
      @(posedge clk);
      pre_addr <= a; pre_data <= d; pre_region <= 0; pre_we <= 1;
      @(posedge clk);
      pre_we <= 0;
    end
  endtask

  integer dot [0:N_J-1];
  integer exp_silu [0:N_J-1];

  initial begin
    $display("================ TB_TOP ================");
    if ($test$plusargs("vcd")) begin
      $dumpfile("sim/tb_top.vcd"); $dumpvars(0, tb_top);
    end
    errs = 0;
    host_start = 0; prog_we = 0; prog_data = 0; prog_addr = 0;
    pre_addr = 0; pre_data = 0; pre_region = 0; pre_we = 0;
    repeat (6) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    // ---- build weight tile (4 rows x 8, INT8: row j = (j+1) constant) ----
    wmem = 0;
    for (j = 0; j < N_J; j = j + 1)
      for (k = 0; k < DIM_K; k = k + 1)
        wmem[j*64 + k*8 +: 8] = (j+1);
    // activation x[k] = (k-4)*16
    amem = 0;
    for (k = 0; k < DIM_K; k = k + 1)
      amem[k*8 +: 8] = $signed((k-4)*16);

    // reference dot products
    for (j = 0; j < N_J; j = j + 1) begin
      dot[j] = 0;
      for (k = 0; k < DIM_K; k = k + 1)
        dot[j] = dot[j] + $signed(amem[k*8 +: 8]) * (j+1);
      exp_silu[j] = ref_silu(dot[j] & 16'hFFFF);
    end

    // ---- preload memory: word 0 = weights, word 1 = activations ----------
    preload(32'd0, wmem);
    preload(32'd1, amem);

    // ---- load program -----------------------------------------------------
    prog_addr = 0; prog_data = mk(`OP_LD,   32'd0, 8'd0, 8'd0); prog_we = 1; @(posedge clk);
    prog_addr = 1; prog_data = mk(`OP_LD,   32'd1, 8'd0, 8'd1); @(posedge clk);
    prog_addr = 2; prog_data = mk(`OP_MV,   32'd0, 8'd0, 8'd0); @(posedge clk);
    prog_addr = 3; prog_data = mk(`OP_MISC, 32'd0, 8'd0, 8'd2); @(posedge clk); // SiLU
    prog_addr = 4; prog_data = mk(`OP_ST,   32'd2, 8'd0, 8'd0); @(posedge clk);
    prog_addr = 5; prog_data = mk(`OP_SYS,  32'd0, 8'd0, 8'd0); @(posedge clk);
    prog_we = 0;

    // ---- launch -----------------------------------------------------------
    @(posedge clk);
    host_start <= 1;
    @(posedge clk);
    host_start <= 0;

    // ---- wait for completion ---------------------------------------------
    timeout = 0;
    while (!host_done && timeout < 2000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!host_done) begin
      $display("FAIL  accelerator did not finish");
      errs = errs + 1;
    end else
      $display("PASS  accelerator finished (%0d cycles)", timeout);

    // ---- check the stored result (word 2 = sign-extended SiLU outputs) ---
    begin
      got = u_top.u_mc.hbm[2];
      for (j = 0; j < N_J; j = j + 1) begin
        g = $signed(got[j*32 +: 32]);
        if (g !== exp_silu[j]) begin
          $display("FAIL  out[%0d] got %0d exp %0d (dot=%0d)",
                   j, g, exp_silu[j], dot[j]);
          errs = errs + 1;
        end else
          $display("PASS  out[%0d] = %0d  (dot %0d -> SiLU)", j, g, dot[j]);
      end
    end

    $display("================ TB_TOP : %0d errors ================", errs);
    if (errs == 0) $display("ALL TOP TESTS PASSED");
    else           $display("TOP TESTS FAILED");
    $finish;
  end

endmodule
