// ============================================================================
//  FlightLLM -- tb_stream.v
//  Functional + throughput test of the streaming datapath (rtl/stream_core.v):
//  N datapaths, N memory ports, double-buffered weights, load/compute overlap.
//
//  NW words of random INT8 weights are streamed through the core; the four
//  accumulated rows must match a reference dot-product sum, and the measured
//  cycles give words/cycle and the effective bandwidth at 225 MHz.
//  Compile with -DST_N to change the number of datapaths/ports (1, 2, 4, 8).
// ============================================================================
`timescale 1ns/1ps
`include "defs.vh"
`ifndef ST_N
  `define ST_N 4
`endif
`ifndef ST_WORDS
  `define ST_WORDS 1024
`endif

module tb_stream;

  localparam N     = `ST_N;
  localparam NW    = `ST_WORDS;

  localparam NJ    = 4;
  localparam DIMK  = 8;
  localparam DEPTH = 4096;

  reg clk = 0; always #5 clk = ~clk;
  reg rst_n = 0;

  reg start;
  reg [31:0] w_base, n_words;
  reg signed [DIMK*`AW-1:0] act;
  wire done;
  wire signed [NJ*`ACCW-1:0] result;

  reg  [N-1:0]      rd_en;
  reg  [N*32-1:0]   rd_addr;
  wire [N*256-1:0]  rd_data;
  wire [N-1:0]      rd_valid;

  reg [31:0]  pre_addr;
  reg [255:0] pre_data;
  reg         pre_we;

  stream_core #(.N(N), .NJ(NJ), .DIMK(DIMK)) dut (
    .clk(clk), .rst_n(rst_n), .start(start), .w_base(w_base), .n_words(n_words),
    .act(act), .done(done), .result(result),
    .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid));

  memory_controller_mp #(.DW(256), .DEPTH(DEPTH), .P(N)) u_mc (
    .clk(clk), .rst_n(rst_n), .rd_en(rd_en), .rd_addr(rd_addr),
    .rd_data(rd_data), .rd_valid(rd_valid),
    .pre_addr(pre_addr), .pre_data(pre_data), .pre_we(pre_we));

  // ---------------- reference ------------------------------------------------
  reg [255:0] wmem [0:NW-1];
  integer ref_rows [0:NJ-1];
  integer c, w, r, k, cyc, errs, tmo, tput_m, bw_m;

  task preload_word;
    input integer idx;
    input [255:0] d;
    begin
      @(posedge clk);
      pre_addr <= idx; pre_data <= d; pre_we <= 1'b1;
      @(posedge clk);
      pre_we <= 1'b0;
    end
  endtask

  initial begin
    $display("================ TB_STREAM (N=%0d datapaths/ports, %0d words) ================", N, NW);
    if ($test$plusargs("vcd")) begin
      $dumpfile($sformatf("sim/tb_stream_N%0d.vcd", N)); $dumpvars(0, tb_stream);
    end
    errs = 0;
    start = 0; w_base = 0; n_words = NW; pre_we = 0; pre_addr = 0; pre_data = 0;
    repeat (4) @(posedge clk); rst_n = 1; repeat (2) @(posedge clk);

    // activation vector: x[k] = (k-4)*8
    act = 0;
    for (k = 0; k < DIMK; k = k + 1) act[k*`AW +: `AW] = $signed((k-4)*8);

    // random weights, then the reference accumulation
    for (r = 0; r < NJ; r = r + 1) ref_rows[r] = 0;
    for (w = 0; w < NW; w = w + 1) begin
      wmem[w] = 0;
      for (k = 0; k < 256; k = k + 8)
        wmem[w][k +: 8] = $signed(($urandom % 256) - 128);
      for (r = 0; r < NJ; r = r + 1)
        for (k = 0; k < DIMK; k = k + 1)
          ref_rows[r] = ref_rows[r] +
            $signed(wmem[w][r*64 + k*8 +: 8]) * $signed(act[k*`AW +: `AW]);
    end

    // preload the memory (1 word per cycle on the preload port)
    for (w = 0; w < NW; w = w + 1) preload_word(w, wmem[w]);

    // ---- run ----------------------------------------------------------------
    @(posedge clk);
    start <= 1'b1;
    @(posedge clk);
    start <= 1'b0;
    cyc = 0;
    tmo = 0;
    while (!done && tmo < 200000) begin
      @(posedge clk);
      if (!done) cyc = cyc + 1;
      tmo = tmo + 1;
    end
    if (!done) begin
      $display("FAIL  streaming run did not finish");
      errs = errs + 1;
    end else
      $display("PASS  finished : %0d cycles for %0d words", cyc, NW);

    // ---- check --------------------------------------------------------------
    for (r = 0; r < NJ; r = r + 1) begin
      if ($signed(result[r*`ACCW +: `ACCW]) !== ref_rows[r]) begin
        $display("FAIL  row %0d : got %0d, expected %0d", r,
                 $signed(result[r*`ACCW +: `ACCW]), ref_rows[r]);
        errs = errs + 1;
      end else
        $display("PASS  row %0d = %0d", r, ref_rows[r]);
    end

    tput_m = (NW*1000) / cyc;                       // words/cycle x1000
    bw_m   = (NW*32*225) / cyc;                     // GB/s x1000 at 225 MHz
    $display("THROUGHPUT: %0d words in %0d cycles = %0d.%03d words/cycle = %0d.%03d bytes/cycle",
             NW, cyc, tput_m/1000, tput_m%1000, (NW*32)/cyc, ((NW*32*1000)/cyc)%1000);
    $display("            at 225 MHz: %0d.%03d GB/s effective weight bandwidth",
             bw_m/1000, bw_m%1000);
    $display("================ TB_STREAM : %0d errors ================", errs);
    if (errs == 0) $display("ALL STREAM TESTS PASSED (N=%0d)", N);
    else           $display("STREAM TESTS FAILED");
    $finish;
  end

endmodule
