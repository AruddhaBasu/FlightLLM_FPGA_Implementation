// ============================================================================
//  FlightLLM -- dsp_group.v  (a "DG" = DSP Group)
// ----------------------------------------------------------------------------
//  SPD packed DSP48 cores cascaded in a *fixed* manner (paper Sec. 3.2.1).
//  Different DGs are chained through a configurable path implemented in vpu.v
//  (Sparse-MUX, Reduction Node, Z-MUX, Overflow Adjust Unit).
// ============================================================================
`include "defs.vh"

module dsp_group #(
  parameter SPD = `SPD,
  parameter AW  = `AW,
  parameter WW  = `WW,
  parameter PW  = `PW,
  parameter SH  = `LSPW
)(
  input  wire signed [SPD*AW-1:0] a,     // SPD activations, lane A
  input  wire signed [SPD*AW-1:0] b,     // SPD activations, lane B
  input  wire signed [SPD*WW-1:0] w,     // SPD shared weights
  input  wire signed [PW-1:0]     cin,   // packed cascade in
  output wire signed [PW-1:0]     acc    // packed cascade out -> next DG / OAU
);
  wire signed [PW-1:0] c [0:SPD];
  assign c[0] = cin;

  genvar i;
  generate
    for (i = 0; i < SPD; i = i + 1) begin : gen_dsp
      dsp48_mac #(.AW(AW), .WW(WW), .PW(PW), .SH(SH)) u_dsp (
        .a    (a[i*AW +: AW]),
        .b    (b[i*AW +: AW]),
        .w    (w[i*WW +: WW]),
        .cin  (c[i]),
        .zsel (1'b0),          // fixed cascade inside the group
        .acc  (c[i+1])
      );
    end
  endgenerate

  assign acc = c[SPD];
endmodule
