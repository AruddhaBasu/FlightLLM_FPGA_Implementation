// ============================================================================
//  FlightLLM -- tb_multicore.v  (3 computing cores, one per SLR of the U280)
// ----------------------------------------------------------------------------
//  * Core c runs the same decode-stage program on its PRIVATE memory region
//    (base = c * CORE_STRIDE) with different activations, so every core must
//    produce its own result (isolation check).
//  * All cores start together and contend for the single memory port: the
//    round-robin arbiter serialises their requests (grant order is logged).
//  * Core 0 sits in the memory controller's SLR (no bridge), cores 1 and 2 are
//    behind 2 and 4 pipeline stages (SLR_STAGES per crossing, each way).
//  * host_done (barrier) must only rise after all three cores reached SYS.
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"

module tb_multicore;

  localparam NC    = 3;
  localparam N_J   = `N_J;      // 4
  localparam DIM_K = `DIM_K;    // 8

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

  flightllm_top #(.CORE_NUM(NC)) u_top (
    .clk(clk), .rst_n(rst_n),
    .host_start(host_start), .host_done(host_done),
    .prog_data(prog_data), .prog_we(prog_we), .prog_addr(prog_addr),
    .pre_addr(pre_addr), .pre_data(pre_data), .pre_region(pre_region), .pre_we(pre_we)
  );

  // ---------------- SiLU reference (mirrors sfu.v, as in tb_top) -----------
  reg signed [15:0] lut [0:255];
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

  function [63:0] mk;
    input [3:0] op; input [31:0] addr; input [7:0] tid; input [7:0] param;
    begin mk = {4'b0, op, addr, tid, param, 8'b0}; end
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

  // ---------------- test state ---------------------------------------------
  integer errs, j, k, c, timeout, g, n_done;
  reg [255:0] wmem, amem, got;
  integer dot [0:NC*N_J-1];
  integer expv [0:NC*N_J-1];
  integer done_at [0:NC-1];
  integer cyc;
  integer grants [0:15];
  integer n_grants;
  reg     seen_done [0:NC-1];

  // cycle counter, grant log and per-core completion log
  // (monitors use their own loop variables: they must not share `c`/`k`/`j`)
  integer mon_i;
  always @(posedge clk) if (rst_n) cyc <= cyc + 1;

  reg busy_q;
  always @(posedge clk) begin
    busy_q <= u_top.busy;
    if (rst_n && u_top.busy && !busy_q && n_grants < 16) begin
      grants[n_grants] = u_top.owner;           // lock acquired by this core
      n_grants = n_grants + 1;
    end
    if (rst_n)
      for (mon_i = 0; mon_i < NC; mon_i = mon_i + 1)
        if (u_top.core_done[mon_i] && !seen_done[mon_i]) begin
          seen_done[mon_i] = 1'b1;
          done_at[mon_i]   = cyc;
        end
  end

  initial begin
    $display("================ TB_MULTICORE (%0d cores) ================", NC);
    if ($test$plusargs("vcd")) begin
      $dumpfile("sim/tb_multicore.vcd"); $dumpvars(0, tb_multicore);
    end
    errs = 0; cyc = 0; n_grants = 0;
    for (c = 0; c < NC; c = c + 1) begin seen_done[c] = 0; done_at[c] = 0; end
    host_start = 0; prog_we = 0; prog_data = 0; prog_addr = 0;
    pre_addr = 0; pre_data = 0; pre_region = 0; pre_we = 0;
    repeat (6) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    // ---- per-core data: weights scaled by core, activations offset by core --
    for (c = 0; c < NC; c = c + 1) begin
      wmem = 0; amem = 0;
      for (j = 0; j < N_J; j = j + 1)
        for (k = 0; k < DIM_K; k = k + 1)
          wmem[j*64 + k*8 +: 8] = (j+1);
      for (k = 0; k < DIM_K; k = k + 1)
        amem[k*8 +: 8] = $signed((k-4)*16 + c);
      preload(c*`CORE_STRIDE + 0, wmem);
      preload(c*`CORE_STRIDE + 1, amem);
      for (j = 0; j < N_J; j = j + 1) begin
        dot[c*N_J + j] = 0;
        for (k = 0; k < DIM_K; k = k + 1)
          dot[c*N_J + j] = dot[c*N_J + j] + $signed(amem[k*8 +: 8]) * (j+1);
        expv[c*N_J + j] = ref_silu(dot[c*N_J + j] & 16'hFFFF);
      end
    end

    // ---- shared program ---------------------------------------------------
    prog_addr = 0; prog_data = mk(`OP_LD,   32'd0, 8'd0, 8'd0); prog_we = 1; @(posedge clk);
    prog_addr = 1; prog_data = mk(`OP_LD,   32'd1, 8'd0, 8'd1); @(posedge clk);
    prog_addr = 2; prog_data = mk(`OP_MV,   32'd0, 8'd0, 8'd0); @(posedge clk);
    prog_addr = 3; prog_data = mk(`OP_MISC, 32'd0, 8'd0, 8'd2); @(posedge clk);
    prog_addr = 4; prog_data = mk(`OP_ST,   32'd2, 8'd0, 8'd0); @(posedge clk);
    prog_addr = 5; prog_data = mk(`OP_SYS,  32'd0, 8'd0, 8'd0); @(posedge clk);
    prog_we = 0;

    // ---- launch all cores together -----------------------------------------
    @(posedge clk);
    host_start <= 1;
    @(posedge clk);
    host_start <= 0;

    timeout = 0;
    while (!host_done && timeout < 4000) begin
      @(posedge clk);
      timeout = timeout + 1;
    end
    if (!host_done) begin
      $display("FAIL  multi-core run did not finish");
      errs = errs + 1;
    end else begin
      // barrier check: every core must have reached SYS before host_done
      n_done = 0;
      for (c = 0; c < NC; c = c + 1) if (u_top.core_done[c]) n_done = n_done + 1;
      if (n_done != NC) begin
        $display("FAIL  host_done raised with only %0d/%0d cores at SYS", n_done, NC);
        errs = errs + 1;
      end else
        $display("PASS  barrier: host_done only after all %0d cores reached SYS", NC);
    end

    // ---- arbitration log ----------------------------------------------------
    $write("INFO  memory-port grant order:");
    for (k = 0; k < n_grants; k = k + 1) $write(" core%0d", grants[k]);
    $display("   (%0d grants)", n_grants);
    for (c = 0; c < NC; c = c + 1)
      $display("INFO  core %0d  SLR %0d  bridge stages %0d  reached SYS at cycle %0d",
               c, c % `SLR_NUM, ((c % `SLR_NUM) > `SLR_MC ? (c % `SLR_NUM) - `SLR_MC : `SLR_MC - (c % `SLR_NUM)) * `SLR_STAGES,
               done_at[c]);

    // ---- per-core result check ---------------------------------------------
    for (c = 0; c < NC; c = c + 1) begin
      got = u_top.u_mc.hbm[c*`CORE_STRIDE + 2];
      for (j = 0; j < N_J; j = j + 1) begin
        if (!($signed(got[j*32 +: 32]) === expv[c*N_J + j])) begin
          $display("FAIL  core%0d out[%0d] got %0d exp %0d (dot=%0d)",
                   c, j, $signed(got[j*32 +: 32]), expv[c*N_J + j], dot[c*N_J + j]);
          errs = errs + 1;
        end else
          $display("PASS  core%0d out[%0d] = %0d  (dot %0d -> SiLU)",
                   c, j, $signed(got[j*32 +: 32]), dot[c*N_J + j]);
      end
    end

    $display("================ TB_MULTICORE : %0d errors ================", errs);
    if (errs == 0) $display("ALL MULTICORE TESTS PASSED");
    else           $display("MULTICORE TESTS FAILED");
    $finish;
  end

endmodule
