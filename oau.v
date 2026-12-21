// ============================================================================
//  FlightLLM -- oau.v  (Overflow Adjust Unit)
// ----------------------------------------------------------------------------
//  Paper Sec. 3.2.1: a DSP48 that shares one weight between two activations
//  only has LSPW (=18) bits per lane, so a long cascade overflows lane A into
//  lane B.  The OAU splits the packed accumulator into a least-significant
//  part (LSP, lane A) and a most-significant part (MSP, lane B); the MSP is
//  delivered to the reduction node (RN) and the cascade is restarted.
//
//  Exactness: a segment of <= SEG_DSP (=8) INT8xINT8 products has a lane-A sum
//  in [-130048, 131072].  The 18-bit field can represent this range except
//  for one code point: 131072 aliases to -131072.  Since -131072 is outside
//  the feasible range, the decoder maps it back to +131072.  With this rule
//  the split is exact:  acc_in == msp + lsp  for every reachable input.
// ============================================================================
`include "defs.vh"

module oau #(
  parameter PW   = `PW,
  parameter LSPW = `LSPW,
  parameter ACCW = `ACCW
)(
  input  wire signed [PW-1:0]   acc_in,  // packed segment accumulator
  output wire signed [ACCW-1:0] lsp,     // lane A partial sum (exact)
  output wire signed [ACCW-1:0] msp      // lane B partial sum (exact)
);
  localparam signed [ACCW-1:0] NEG_HALF = -(1 << (LSPW-1));  // -2^17
  localparam signed [ACCW-1:0] POS_HALF =  (1 << (LSPW-1));  // +2^17

  wire [LSPW-1:0]        raw   = acc_in[LSPW-1:0];
  wire signed [ACCW-1:0] lo_s  = {{(ACCW-LSPW){raw[LSPW-1]}}, raw};  // sign-extend 18 -> ACCW
  wire signed [ACCW-1:0] lo    = (lo_s == NEG_HALF) ? POS_HALF : lo_s;
  wire signed [PW-1:0]   lo_p  = {{(PW-ACCW){lo[ACCW-1]}}, lo};
  wire signed [PW-1:0]   diff  = acc_in - lo_p;               // multiple of 2^LSPW
  wire signed [PW-1:0]   hi    = diff >>> LSPW;

  assign lsp = lo;
  assign msp = hi[ACCW-1:0];   // segment MSP fits ACCW (|msp| <= 2^17 for 8 DSPs)
endmodule
