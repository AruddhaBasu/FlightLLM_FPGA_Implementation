// ============================================================================
//  FlightLLM -- isa_decode.v
// ----------------------------------------------------------------------------
//  Decoder for the FlightLLM instruction set (Table 1):
//    LD   load  data from HBM/DDR to on-chip buffer
//    ST   store data from on-chip buffer to HBM/DDR
//    MM   matrix-matrix multiply   C = X W^T + b
//    MV   matrix-vector multiply   c = x W^T + b
//    MISC LayerNorm / SiLU / Softmax / Eltwise
//    SYS  synchronize between SLRs or with the host CPU
//
//  64-bit instruction word:
//    [63:60] reserved
//    [59:56] opcode
//    [55:24] addr        (off-chip address for LD/ST)
//    [23:16] tid         (buffer slot / destination id)
//    [15:8]  param       (width/sign for LD, op sub-code for MISC)
//    [7:0]   reserved
// ============================================================================
`include "defs.vh"

module isa_decode (
  input  wire [63:0] instr,
  output wire [3:0]  op,
  output wire [31:0] addr,
  output wire [7:0]  tid,
  output wire [7:0]  param
);
  assign op    = instr[59:56];
  assign addr  = instr[55:24];
  assign tid   = instr[23:16];
  assign param = instr[15:8];
endmodule
