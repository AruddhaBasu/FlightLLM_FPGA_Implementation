// ============================================================================
//  FlightLLM -- flightllm_top.v  (top-level accelerator, multi-core / multi-SLR)
// ----------------------------------------------------------------------------
//  "The overall hardware architecture of FlightLLM mainly includes a task
//   scheduler, memory controller, and multiple computing cores." (Sec. 3.1)
//
//  Placement (paper Sec. 4.4 / U280 floorplan):
//    * the memory controller (HBM/DDR ports) is in SLR `SLR_MC`;
//    * core c is placed in SLR (c mod SLR_NUM);
//    * every request and response crossing an SLR boundary goes through an
//      slr_bridge register slice of SLR_STAGES stages per crossing.
//
//  Memory system:
//    * each core owns a region of the off-chip address space
//      (base = core * CORE_STRIDE), so identical programs run on private data;
//    * one request is in flight at a time.  A round-robin arbiter grants the
//      memory port to a requesting core and holds it until that core's
//      response (read data or write completion) returns to the core side.
//      Cores hold their request until acknowledged (req_ack).
//
//  Synchronisation: a SYS instruction ends a core's program; the task
//  scheduler raises host_done only when every core has reached SYS (barrier).
// ============================================================================
`include "defs.vh"

module flightllm_top #(
  parameter CORE_NUM   = `CORE_NUM,
  parameter PROG_DEPTH = 16
)(
  input  wire clk,
  input  wire rst_n,

  // host interface
  input  wire host_start,
  output wire host_done,

  // program load (broadcast to all cores)
  input  wire [63:0] prog_data,
  input  wire        prog_we,
  input  wire [$clog2(PROG_DEPTH)-1:0] prog_addr,

  // memory preload port (testbench fills the memory controller)
  input  wire [31:0]  pre_addr,
  input  wire [255:0] pre_data,
  input  wire         pre_region,
  input  wire         pre_we
);

  localparam IDX  = (CORE_NUM > 1) ? $clog2(CORE_NUM) : 1;
  localparam REQW = 1 + 1 + 32 + 256;   // {rd_en, wr_en, addr, wr_data}
  localparam RSPW = 1 + 1 + 256;        // {valid, is_rd, rd_data}

  // ---- helpers: SLR placement (constant functions) ------------------------
  function integer slr_of;
    input integer c;
    begin slr_of = c % `SLR_NUM; end
  endfunction
  function integer hops_of;
    input integer c;
    integer d;
    begin
      d = slr_of(c) - `SLR_MC;
      hops_of = (d < 0) ? -d : d;
    end
  endfunction

  wire [CORE_NUM-1:0] core_start;
  wire [CORE_NUM-1:0] core_done;

  // per-core memory-side ports
  wire [CORE_NUM-1:0] c_rd_en, c_wr_en;
  wire [CORE_NUM-1:0] c_rd_valid;
  wire [CORE_NUM-1:0] c_rel;            // response returned to this core (lock release)
  wire [31:0]  c_rd_addr [0:CORE_NUM-1];
  wire [255:0] c_wr_data [0:CORE_NUM-1];
  wire [255:0] c_rd_data [0:CORE_NUM-1];

  // ---- memory controller ---------------------------------------------------
  wire        mc_rd_en, mc_wr_en;
  wire [31:0] mc_rd_addr, mc_wr_addr;
  wire [255:0] mc_wr_data;
  wire [255:0] mc_rd_data;
  wire        mc_rd_valid;
  reg         mc_wr_done;

  memory_controller #(.DW(256), .DEPTH(1024)) u_mc (
    .clk(clk), .rst_n(rst_n),
    .rd_en(mc_rd_en), .rd_region(1'b0), .rd_addr(mc_rd_addr),
    .rd_data(mc_rd_data), .rd_valid(mc_rd_valid),
    .wr_en(mc_wr_en), .wr_region(1'b0), .wr_addr(mc_wr_addr),
    .wr_data(mc_wr_data),
    .pre_addr(pre_addr), .pre_data(pre_data),
    .pre_region(pre_region), .pre_we(pre_we)
  );

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) mc_wr_done <= 1'b0;
    else        mc_wr_done <= mc_wr_en;        // write completion (posted write)
  end

  task_scheduler #(.CORE_NUM(CORE_NUM)) u_ts (
    .clk(clk), .rst_n(rst_n),
    .host_start(host_start),
    .core_done(core_done),
    .core_start(core_start),
    .host_done(host_done)
  );

  // ---- arbiter: round-robin, lock until response ---------------------------
  wire [CORE_NUM-1:0] req = c_rd_en | c_wr_en;
  reg  [CORE_NUM-1:0] ack;
  reg  busy;
  reg  [IDX-1:0] owner;
  reg  [IDX-1:0] last;
  integer q, cand, gi;
  reg     found;

  always @* begin
    ack = {CORE_NUM{1'b0}};
    found = 1'b0;
    gi = 0;
    cand = 0;
    if (!busy) begin
      for (q = 0; q < CORE_NUM; q = q + 1) begin
        cand = (q + 1 + {{(32-IDX){1'b0}}, last}) % CORE_NUM;
        if (!found && req[cand]) begin
          found = 1'b1;
          gi    = cand;
        end
      end
    end
    if (found) ack[gi] = 1'b1;
  end

  // ---- per-core request / response paths -----------------------------------
  wire [REQW-1:0] req_bus  [0:CORE_NUM-1];   // core side, after grant
  wire [REQW-1:0] req_mc   [0:CORE_NUM-1];   // memory side, after SLR bridge
  wire [RSPW-1:0] rsp_mc   [0:CORE_NUM-1];   // memory side, before bridge
  wire [RSPW-1:0] rsp_core [0:CORE_NUM-1];   // core side, after bridge
  wire [REQW-1:0] acc      [0:CORE_NUM];     // OR-merge of the (one-hot) requests

  wire rsp_any = mc_rd_valid | mc_wr_done;
  wire release_now;

  genvar c;
  generate
    assign acc[0] = {REQW{1'b0}};
    for (c = 0; c < CORE_NUM; c = c + 1) begin : gen_core
      // ---- core instance ---------------------------------------------------
      wire [31:0] core_addr_raw;
      flightllm_core #(.PROG_DEPTH(PROG_DEPTH)) u_core (
        .clk(clk), .rst_n(rst_n),
        .start(core_start[c]), .done(core_done[c]),
        .prog_data(prog_data), .prog_we(prog_we), .prog_addr(prog_addr),
        .rd_en(c_rd_en[c]), .wr_en(c_wr_en[c]),
        .mem_addr(core_addr_raw),
        .rd_data(c_rd_data[c]), .rd_valid(c_rd_valid[c]),
        .wr_data(c_wr_data[c]),
        .req_ack(ack[c])
      );
      // private address region for this core
      assign c_rd_addr[c] = core_addr_raw + c * `CORE_STRIDE;

      // ---- request: granted core -> (SLR bridge) -> memory controller ------
      assign req_bus[c] = ack[c]
          ? {c_rd_en[c], c_wr_en[c], c_rd_addr[c], c_wr_data[c]}
          : {REQW{1'b0}};
      slr_bridge #(.W(REQW), .STAGES(hops_of(c) * `SLR_STAGES)) u_req (
        .clk(clk), .rst_n(rst_n), .din(req_bus[c]), .dout(req_mc[c])
      );
      assign acc[c+1] = acc[c] | req_mc[c];

      // ---- response: memory controller -> (SLR bridge) -> owning core ------
      assign rsp_mc[c] = (busy && owner == c)
          ? {rsp_any, mc_rd_valid, mc_rd_data}
          : {RSPW{1'b0}};
      slr_bridge #(.W(RSPW), .STAGES(hops_of(c) * `SLR_STAGES)) u_rsp (
        .clk(clk), .rst_n(rst_n), .din(rsp_mc[c]), .dout(rsp_core[c])
      );
      assign c_rd_valid[c] = rsp_core[c][257] & rsp_core[c][256];
      assign c_rel[c]      = rsp_core[c][257];
      assign c_rd_data[c]  = rsp_core[c][255:0];
    end
  endgenerate

  // the granted request, merged across cores (only one is non-zero)
  wire [REQW-1:0] mc_bus = acc[CORE_NUM];
  assign mc_rd_en   = mc_bus[289];
  assign mc_wr_en   = mc_bus[288];
  assign mc_rd_addr = mc_bus[287:256];
  assign mc_wr_addr = mc_bus[287:256];
  assign mc_wr_data = mc_bus[255:0];

  assign release_now = |c_rel;

  // ---- lock / round-robin pointer ------------------------------------------
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      busy  <= 1'b0;
      owner <= {IDX{1'b0}};
      last  <= CORE_NUM - 1;
    end else if (!busy) begin
      if (|ack) begin
        busy  <= 1'b1;
        owner <= gi[IDX-1:0];
        last  <= gi[IDX-1:0];
      end
    end else if (release_now) begin
      busy <= 1'b0;
    end
  end

endmodule
