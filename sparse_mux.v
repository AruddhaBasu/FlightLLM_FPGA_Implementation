// ============================================================================
//  FlightLLM -- sparse_mux.v
// ----------------------------------------------------------------------------
//  Sparse MUX (paper Sec. 3.2.1, Fig. 5(b)/(d)):
//  "each activation is selected from multiple inputs according to the sparse
//  index. With this sparse-based multiplexer, only nonzero inputs are sent to
//  the DSP48 core."
//
//  For an N:M sparse pattern, each DSP lane selects one of M candidate
//  activations (M = `MUXW) through this mux, driven by a sparse index.  In
//  the dense case the indices are simply sequential (0,1,2,...), which
//  degenerates to a routing mux.
// ============================================================================
`include "defs.vh"

module sparse_mux #(
  parameter MUXW = `MUXW,
  parameter AW   = `AW
)(
  input  wire                  [MUXW*AW-1:0] pool,  // MUXW candidate activations
  input  wire [$clog2(MUXW)-1:0]             sel,   // sparse index selects one
  output wire signed              [AW-1:0]   out
);
  assign out = pool[sel*AW +: AW];
endmodule
