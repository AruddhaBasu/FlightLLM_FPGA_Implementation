// ============================================================================
//  FlightLLM -- mmu.v  (Memory Management Unit)
// ----------------------------------------------------------------------------
//  "MMU reduces memory access overheads by designing customized quantization
//  units for low-bit mixed-precision and optimizing data placement for
//  off-chip memory."  (paper Sec. 3.1)
//
//  This MMU provides:
//   1. a bank of NCH parallel mixed-precision dequantization units (the
//      "set of parallel bit-width expansion units", Sec. 4.3), which expand
//      compactly-stored 2/3/4-bit weights to unified INT8 for the MPE;
//   2. address generation with HBM/DDR channel partitioning: consecutive
//      addresses are striped across NCH channels so the hardware decoder can
//      launch NCH memory requests concurrently (Sec. 5.2.2).
// ============================================================================
`include "defs.vh"

module mmu #(
  parameter BW  = 4,
  parameter NCH = 8
)(
  input  wire clk,
  input  wire rst_n,

  // ---- packed weight fetch (from memory controller) ----------------------
  input  wire [NCH*BW-1:0] w_packed,     // NCH packed low-bit weights
  input  wire [1:0]        width,        // 2/3/4/8-bit select
  input  wire              sign,
  input  wire signed [7:0] scale,        // shared per-group scale (INT8)
  input  wire              deq_valid,
  output reg               deq_ready,
  output wire signed [NCH*8-1:0] w_int8, // dequantized INT8 (NCH lanes)
  output reg               w_valid,

  // ---- address generation ------------------------------------------------
  input  wire [31:0] base_addr,
  input  wire [31:0] offset,
  output wire [31:0] eff_addr,
  output wire [$clog2(NCH)-1:0] channel
);

  wire signed [NCH*8-1:0] deq_out;

  genvar c;
  generate
    for (c = 0; c < NCH; c = c + 1) begin : gen_deq
      dequant #(.BW(BW)) u_deq (
        .clk   (clk),
        .rst_n (rst_n),
        .w_in  (w_packed[c*BW +: BW]),
        .width (width),
        .sign  (sign),
        .scale (scale),
        .w_out (deq_out[c*8 +: 8])
      );
    end
  endgenerate

  // w_int8 is presented combinationally (= deq_out) so that it is valid in
  // the SAME cycle w_valid is asserted (the dequant banks already add one
  // register of latency; registering w_int8 again would de-align the
  // valid/data handshake).
  assign w_int8 = deq_out;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      w_valid <= 1'b0; deq_ready <= 1'b0;
    end else begin
      w_valid   <= deq_valid;
      deq_ready <= deq_valid;
    end
  end

  // ---- address + channel partitioning (striping) --------------------------
  assign eff_addr = base_addr + offset;
  assign channel  = eff_addr[$clog2(NCH)-1:0];

endmodule
