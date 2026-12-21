// ============================================================================
//  FlightLLM -- vpu.v  (Vector Processing Unit = one CSD-Chain)
// ----------------------------------------------------------------------------
//  The VPU performs two dot products (lane A / lane B) against a shared weight
//  vector of NLANE = K*SPD packed DSP48 MACs (paper Sec. 3.2).  It is built
//  from the Configurable Sparse DSP chain (CSD-Chain):
//
//   * Sparse MUX    : each DSP lane selects one of MUXW activations by index.
//   * DSP groups    : K groups of SPD packed DSP48 cores (fixed cascade).
//   * Reduction Node: each group exposes its partial sum (RN output).
//   * Z-MUX         : group_break[i] starts a new independent sub-chain at i+1.
//   * OAU           : for chains longer than SEG_DSP (=8) DSP48s the cascade
//                     is split every 8 DSPs.  The lane-A part (LSP) is folded
//                     into the RN running sum and the cascade restarts; the
//                     lane-B part (MSP) is accumulated the same way.
//
//  Sub-chain semantics (identical for any chain length):
//      rn_a[i] = sum of lane-A products from the start of the current sub-chain
//                up to and including group i   (likewise rn_b / lane B)
//      out_a   = rn_a[K-1]
//
//  Modes: dense (mode=0) uses sequential sparse-MUX indices; sparse (mode=1)
//  uses the supplied N:M indices (SpMM / SpMV).
// ============================================================================
`include "defs.vh"

module vpu #(
  parameter K     = 16,
  parameter SPD   = `SPD,
  parameter AW    = `AW,
  parameter WW    = `WW,
  parameter ACCW  = `ACCW,
  parameter MUXW  = `MUXW,
  parameter PW    = `PW,
  parameter SH    = `LSPW,
  parameter SEG   = `SEG_DSP,
  parameter NLANE = K*SPD
)(
  input  wire clk,        // kept for interface compatibility (datapath is combinational)
  input  wire rst_n,

  // Shared weight vector, NLANE entries of WW bits.
  input  wire signed [K*SPD*WW-1:0] w,

  // Activation vectors (NLANE elements).  They are partitioned into blocks of
  // MUXW elements; lane l selects one element inside its own block (sparse
  // MUX).  Dense mode (sel = l mod MUXW) is the identity mapping.
  input  wire signed [NLANE*AW-1:0] pool_a,
  input  wire signed [NLANE*AW-1:0] pool_b,

  // Per-DSP sparse indices (NLANE entries of SELW bits each).
  input  wire [K*SPD*$clog2(MUXW)-1:0] sel_a,
  input  wire [K*SPD*$clog2(MUXW)-1:0] sel_b,

  // 0 = dense (sequential select), 1 = sparse (indexed select).
  input  wire       mode,
  // group_break[i] = 1 => reduction node after group i breaks the sub-chain.
  input  wire [K-1:0] group_break,

  // Final outputs (lanes A/B) = last reduction node.
  output wire signed [ACCW-1:0] out_a,
  output wire signed [ACCW-1:0] out_b,

  // Per-group reduction-node outputs, K groups x 2 lanes.
  output wire signed [K*ACCW-1:0] group_out_a,
  output wire signed [K*ACCW-1:0] group_out_b
);

  localparam SELW   = $clog2(MUXW);
  // Lanes are partitioned into MUX blocks of MUXW: NLANE must be a multiple of MUXW
  // (K = 4, 8, 12, 16 ... for MUXW = 8).  Violations break the pool indexing.
  localparam NLANE_OK = ((NLANE % MUXW) == 0) ? 1 : 0;
  localparam OAU_EN = (NLANE > SEG);   // OAU forwarding only for long chains

  // ---- Sparse MUX : pick one activation per DSP lane ---------------------
  wire signed [NLANE*AW-1:0] mux_a_out;
  wire signed [NLANE*AW-1:0] mux_b_out;

  genvar l;
  generate
    for (l = 0; l < NLANE; l = l + 1) begin : gen_mux
      localparam BLK = (l / MUXW) * MUXW;         // first element of lane's block
      wire [SELW-1:0] dense_sel = l[SELW-1:0];   // MUXW is a power of two
      wire [SELW-1:0] sel_a_eff = mode ? sel_a[l*SELW +: SELW] : dense_sel;
      wire [SELW-1:0] sel_b_eff = mode ? sel_b[l*SELW +: SELW] : dense_sel;

      sparse_mux #(.MUXW(MUXW), .AW(AW)) u_mux_a (
        .pool (pool_a[BLK*AW +: MUXW*AW]), .sel (sel_a_eff), .out (mux_a_out[l*AW +: AW]));
      sparse_mux #(.MUXW(MUXW), .AW(AW)) u_mux_b (
        .pool (pool_b[BLK*AW +: MUXW*AW]), .sel (sel_b_eff), .out (mux_b_out[l*AW +: AW]));
    end
  endgenerate

  // ---- Per-group wiring ---------------------------------------------------
  wire signed [PW-1:0]   g_cin [0:K-1];   // packed cascade into group i
  wire signed [PW-1:0]   g_acc [0:K-1];   // packed cascade out of group i
  wire signed [ACCW-1:0] lsp   [0:K-1];   // OAU lane-A part of group i's segment
  wire signed [ACCW-1:0] msp   [0:K-1];   // OAU lane-B part of group i's segment
  wire signed [ACCW-1:0] L_in  [0:K-1];   // lane-A sum of completed segments
  wire signed [ACCW-1:0] H_in  [0:K-1];   // lane-B sum of completed segments
  wire signed [ACCW-1:0] rn_a  [0:K-1];
  wire signed [ACCW-1:0] rn_b  [0:K-1];
  wire                   zsel  [0:K-1];
  wire                   oau_at[0:K-1];   // OAU segment boundary after group i

  genvar i;
  generate
    for (i = 0; i < K; i = i + 1) begin : gen_group
      // OAU boundary every SEG DSP48s, never after the last group.
      assign oau_at[i] = (OAU_EN && ((((i+1)*SPD) % SEG) == 0) && (i < K-1)) ? 1'b1 : 1'b0;

      if (i == 0) begin : g_first
        assign zsel[i]  = 1'b0;
        assign g_cin[i] = {PW{1'b0}};
        assign L_in[i]  = {ACCW{1'b0}};
        assign H_in[i]  = {ACCW{1'b0}};
      end else begin : g_next
        // Z-MUX: a reduction-node break upstream starts a new sub-chain.
        assign zsel[i]  = group_break[i-1];
        // Cascade restarts after an OAU boundary or a Z-MUX break.
        assign g_cin[i] = (zsel[i] | oau_at[i-1]) ? {PW{1'b0}} : g_acc[i-1];
        // Completed-segment sums: folded in at an OAU boundary, cleared on a break.
        assign L_in[i]  = zsel[i] ? {ACCW{1'b0}}
                        : (oau_at[i-1] ? (L_in[i-1] + lsp[i-1]) : L_in[i-1]);
        assign H_in[i]  = zsel[i] ? {ACCW{1'b0}}
                        : (oau_at[i-1] ? (H_in[i-1] + msp[i-1]) : H_in[i-1]);
      end

      dsp_group #(.SPD(SPD), .AW(AW), .WW(WW), .PW(PW), .SH(SH)) u_dg (
        .a   (mux_a_out[(i*SPD)*AW +: SPD*AW]),
        .b   (mux_b_out[(i*SPD)*AW +: SPD*AW]),
        .w   (w[(i*SPD)*WW +: SPD*WW]),
        .cin (g_cin[i]),
        .acc (g_acc[i])
      );

      oau #(.PW(PW), .LSPW(SH), .ACCW(ACCW)) u_oau (
        .acc_in (g_acc[i]),
        .lsp    (lsp[i]),
        .msp    (msp[i])
      );

      assign rn_a[i] = L_in[i] + lsp[i];
      assign rn_b[i] = H_in[i] + msp[i];
      assign group_out_a[i*ACCW +: ACCW] = rn_a[i];
      assign group_out_b[i*ACCW +: ACCW] = rn_b[i];
    end
  endgenerate

  assign out_a = rn_a[K-1];
  assign out_b = rn_b[K-1];

endmodule
