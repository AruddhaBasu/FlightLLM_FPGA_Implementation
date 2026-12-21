// ============================================================================
//  FlightLLM -- memory_controller_mp.v  (multi-port off-chip memory model)
// ----------------------------------------------------------------------------
//  P independent read ports, each accepting one request per cycle with a
//  1-cycle read latency, modelling P parallel HBM channels being driven at the
//  same time.  This is what lets the streaming core feed one weight word per
//  port per cycle instead of serialising a single request at a time.
// ============================================================================
module memory_controller_mp #(
  parameter DW    = 256,
  parameter DEPTH = 4096,
  parameter P     = 4
)(
  input  wire clk,
  input  wire rst_n,
  input  wire [P-1:0]        rd_en,
  input  wire [P*32-1:0]     rd_addr,
  output reg  [P*DW-1:0]     rd_data,
  output reg  [P-1:0]        rd_valid,
  // preload port (testbench fills memory directly)
  input  wire [31:0] pre_addr,
  input  wire [DW-1:0] pre_data,
  input  wire        pre_we
);
  reg [DW-1:0] mem [0:DEPTH-1];
  integer p;
  always @(posedge clk) begin
    if (pre_we) mem[pre_addr] <= pre_data;
    for (p = 0; p < P; p = p + 1) begin
      rd_valid[p] <= rd_en[p];
      if (rd_en[p]) rd_data[p*DW +: DW] <= mem[rd_addr[p*32 +: 32]];
    end
  end
endmodule
