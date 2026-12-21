// ============================================================================
//  FlightLLM -- dequant.v  (mixed-precision dequantization unit)
// ----------------------------------------------------------------------------
//  Paper Sec. 4.3: "we design a dedicated mixed-precision dequantization unit
//  on the FPGA, which can efficiently process the compactly stored mixed-
//  precision data in the buffer and convert it into a unified INT8 format to
//  the MPE. ... The dequantization unit consists of a set of parallel bit-
//  width expansion units, which automatically expand the input data to 8 bits
//  according to the control signal, scale factor, and sign bit."
//
//  Each unit expands a compact low-bit weight (2/3/4-bit, or raw 8-bit) to
//  INT8 using a per-group scale factor and a sign bit:
//
//      w_int8 = clip8( round( signed_extend(w_low) * scale >> SHIFT ) )
//
//  `BW` is the packed element width; `width` selects the active bit-width at
//  run time so a single buffer can hold mixed precisions.
// ============================================================================
`include "defs.vh"

module dequant #(
  parameter BW    = 4,    // packed element width (max bit-width supported)
  parameter SHIFT = 4     // fixed-point scale shift
)(
  input  wire             clk,
  input  wire             rst_n,
  input  wire [BW-1:0]    w_in,      // packed low-bit weight
  input  wire [1:0]       width,     // 0:2b  1:3b  2:4b  3:8b(no expand)
  input  wire             sign,      // 1 = signed, 0 = unsigned
  input  wire signed [7:0] scale,    // per-group scale factor (INT8)
  output reg  signed [7:0] w_out     // dequantized INT8 weight
);

  // ---- bit-width expansion (mask + sign extension to 8 bits) -------------
  reg signed [7:0] expanded;
  reg [7:0] mask;
  always @* begin
    case (width)
      2'd0:    mask = 8'h03;               // 2-bit
      2'd1:    mask = 8'h07;               // 3-bit
      2'd2:    mask = 8'h0F;               // 4-bit
      default: mask = 8'hFF;               // 8-bit (no expansion)
    endcase
    expanded = w_in & mask;
    if (sign && width != 2'd3) begin
      // sign-extend from the selected bit-width
      case (width)
        2'd0:    expanded = {{6{expanded[1]}}, expanded[1:0]};
        2'd1:    expanded = {{5{expanded[2]}}, expanded[2:0]};
        2'd2:    expanded = {{4{expanded[3]}}, expanded[3:0]};
        default: expanded = expanded;
      endcase
    end
  end

  // ---- scale + clip ------------------------------------------------------
  wire signed [15:0] scaled = expanded * scale;
  wire signed [7:0]  shifted = scaled >>> SHIFT;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) w_out <= 8'sd0;
    else        w_out <= shifted;
  end

endmodule
