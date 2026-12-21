// ============================================================================
//  FlightLLM -- dsp48_mac.v
// ----------------------------------------------------------------------------
//  Models ONE DSP48E2 core performing TWO INT8 multiply-accumulates that share
//  a weight (paper Sec. 3.2.1, "two INT8 MACs on DSP48", Xilinx WP486).
//
//  The two activations are packed into a single 26-bit multiplicand
//        packed = (b << LSPW) + a            (pre-adder)
//  and multiplied by the shared weight w in ONE multiplier:
//        P      = packed * w = (b*w) << LSPW  +  (a*w)
//  so the lane-A product a*w sits in the low LSPW bits and the lane-B product
//  b*w in the high bits of the 48-bit P register.  Accumulating along the
//  cascade keeps the same packing: acc = cin + P.
//
//  zsel (Z-MUX) forces the cascade input to zero, starting a new sub-chain.
//  The lanes are separated by the Overflow Adjust Unit (oau.v).
// ============================================================================
`include "defs.vh"

module dsp48_mac #(
  parameter AW   = `AW,
  parameter WW   = `WW,
  parameter PW   = `PW,
  parameter SH   = `LSPW
)(
  input  wire signed [AW-1:0] a,     // activation, lane A
  input  wire signed [AW-1:0] b,     // activation, lane B
  input  wire signed [WW-1:0] w,     // shared weight (weight reuse)
  input  wire signed [PW-1:0] cin,   // packed cascade accumulator in
  input  wire                 zsel,  // 1 => start a new sub-chain
  output wire signed [PW-1:0] acc    // packed cascade accumulator out
);
  // explicit sign extension to the P-register width
  wire signed [PW-1:0] a_x      = {{(PW-AW){a[AW-1]}}, a};
  wire signed [PW-1:0] b_x      = {{(PW-AW){b[AW-1]}}, b};
  wire signed [PW-1:0] w_x      = {{(PW-WW){w[WW-1]}}, w};
  wire signed [PW-1:0] packed_a = (b_x <<< SH) + a_x;   // pre-adder
  wire signed [PW-1:0] prod     = packed_a * w_x;       // one multiplier
  wire signed [PW-1:0] c        = zsel ? {PW{1'b0}} : cin;

  assign acc = c + prod;
endmodule
