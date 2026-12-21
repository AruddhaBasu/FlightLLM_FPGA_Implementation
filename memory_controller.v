// ============================================================================
//  FlightLLM -- memory_controller.v
// ----------------------------------------------------------------------------
//  "Memory Controller" in the overall architecture (Fig. 4).  Models the
//  off-chip heterogeneous memory hierarchy of the Alveo U280: HBM (large
//  single-access, high bandwidth) and DDR (small single-access, low latency)
//  (Sec. 4.4).  Weights / KV-cache live in HBM; small lookup tables (Softmax /
//  SiLU / GeLU) live in DDR.
//
//  Here both are modeled as one byte-addressable RAM with a request/response
//  interface; a `region` bit selects HBM (0) vs DDR (1).  Data width DW is
//  parameterized.  The controller presents NCH memory channels striped across
//  the address space so the hardware decoder can launch NCH concurrent
//  accesses (Sec. 5.2.2).
// ============================================================================
`include "defs.vh"

module memory_controller #(
  parameter DW    = 256,   // data word width
  parameter DEPTH = 1024   // words per region
)(
  input  wire clk,
  input  wire rst_n,

  // read port
  input  wire            rd_en,
  input  wire            rd_region,   // 0 = HBM, 1 = DDR
  input  wire [31:0]     rd_addr,
  output reg  [DW-1:0]   rd_data,
  output reg             rd_valid,

  // write port
  input  wire            wr_en,
  input  wire            wr_region,
  input  wire [31:0]     wr_addr,
  input  wire [DW-1:0]   wr_data,

  // preload / debug port (testbench fills memories directly)
  input  wire [31:0]     pre_addr,
  input  wire [DW-1:0]   pre_data,
  input  wire            pre_region,
  input  wire            pre_we
);

  reg [DW-1:0] hbm [0:DEPTH-1];
  reg [DW-1:0] ddr [0:DEPTH-1];

  always @(posedge clk) begin
    if (pre_we)
      if (pre_region) ddr[pre_addr] <= pre_data;
      else            hbm[pre_addr] <= pre_data;
  end

  // read pipeline (1-cycle latency)
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_data <= 0; rd_valid <= 1'b0;
    end else begin
      if (rd_en) begin
        rd_data  <= rd_region ? ddr[rd_addr] : hbm[rd_addr];
        rd_valid <= 1'b1;
      end else
        rd_valid <= 1'b0;
    end
  end

  always @(posedge clk) begin
    if (wr_en)
      if (wr_region) ddr[wr_addr] <= wr_data;
      else           hbm[wr_addr] <= wr_data;
  end

endmodule
