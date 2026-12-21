// ============================================================================
//  FlightLLM -- vpu_pipe.v  (pipelined Configurable Sparse DSP chain)
// ----------------------------------------------------------------------------
//  Same function as vpu.v (the combinational CSD-chain), but the chain is split
//  into K pipeline stages, one per DSP group, so the combinational path between
//  registers contains a single group (SPD cascaded DSP48s, sparse MUX, OAU)
//  instead of the whole chain.
//
//    latency    = K + 1 cycles (K stages + output register)
//    throughput = 1 tile/cycle (II = 1): a new tile may be launched every cycle
//
//  A tile carries its own weights, sparse indices and group_break flags through
//  small tapped delay lines, so stage g sees the control of the tile it is
//  working on (input delayed by g cycles, g = 0..K-1).  Stage g reads the
//  partial sum register written by stage g-1 on the previous cycle.
//
//  Semantics are unchanged from vpu.v: for the same input stream, out_a/out_b
//  are the reduction node of the last group (tb/tb_vpu_pipe.v compares the two
//  units on random streams for K = 4, 8, 12 and 16, i.e. with 0, 1, 2 and 3
//  OAU segment boundaries inside the chain).
//
//  Only the final output is exposed: capturing the intermediate reduction nodes
//  would need an OAU plus an adder on the registered path, which would become
//  the new critical path of the stage.
// ============================================================================
`include "defs.vh"

module vpu_pipe #(
  parameter K     = `K,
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
  input  wire clk,
  input  wire rst_n,
  input  wire in_valid,

  input  wire signed [NLANE*WW-1:0] w,
  input  wire signed [NLANE*AW-1:0] pool_a,
  input  wire signed [NLANE*AW-1:0] pool_b,
  input  wire [NLANE*$clog2(MUXW)-1:0] sel_a,
  input  wire [NLANE*$clog2(MUXW)-1:0] sel_b,
  input  wire       mode,
  input  wire [K-1:0] group_break,

  output reg  out_valid,
  output wire signed [ACCW-1:0] out_a,
  output wire signed [ACCW-1:0] out_b
);
  localparam SELW   = $clog2(MUXW);
  localparam DL     = (K > 1) ? (K - 1) : 1;
  localparam OAU_EN = (NLANE > SEG);

  // -------------------- tapped delay lines (per-tile control/data) --------
  reg signed [NLANE*WW-1:0]   dw  [0:DL-1];
  reg signed [NLANE*AW-1:0]   dpa [0:DL-1];
  reg signed [NLANE*AW-1:0]   dpb [0:DL-1];
  reg [NLANE*SELW-1:0]        dsa [0:DL-1];
  reg [NLANE*SELW-1:0]        dsb [0:DL-1];
  reg [K-1:0]                 dgb [0:DL-1];

  integer dli;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (dli = 0; dli < DL; dli = dli + 1) begin
        dw[dli] <= 0; dpa[dli] <= 0; dpb[dli] <= 0;
        dsa[dli] <= 0; dsb[dli] <= 0; dgb[dli] <= 0;
      end
    end else begin
      dw[0]  <= w;     dpa[0] <= pool_a;  dpb[0] <= pool_b;
      dsa[0] <= sel_a; dsb[0] <= sel_b;   dgb[0] <= group_break;
      for (dli = 1; dli < DL; dli = dli + 1) begin
        dw[dli] <= dw[dli-1];   dpa[dli] <= dpa[dli-1]; dpb[dli] <= dpb[dli-1];
        dsa[dli] <= dsa[dli-1]; dsb[dli] <= dsb[dli-1]; dgb[dli] <= dgb[dli-1];
      end
    end
  end

  // -------------------- stage registers ------------------------------------
  reg signed [PW-1:0]   s_r [0:K-1];      // packed 48-bit cascade partial sum
  reg signed [ACCW-1:0] L_r [0:K-1];      // lane-A sum of finished OAU segments
  reg signed [ACCW-1:0] H_r [0:K-1];      // lane-B sum of finished OAU segments
  reg [K-1:0] wf;                         // wavefront: wf[g] high => stage g busy
  reg signed [ACCW-1:0] out_a_r, out_b_r;

  genvar g, l;
  generate
    for (g = 0; g < K; g = g + 1) begin : gen_g
      // ---- control of the tile currently held by this stage --------------
      wire signed [NLANE*WW-1:0] gw;
      wire signed [NLANE*AW-1:0] gpa, gpb;
      wire [NLANE*SELW-1:0]      gsa, gsb;
      wire [K-1:0]               ggb;
      if (g == 0) begin : g_tap0
        assign gw = w; assign gpa = pool_a; assign gpb = pool_b;
        assign gsa = sel_a; assign gsb = sel_b; assign ggb = group_break;
      end else begin : g_tapn
        assign gw = dw[g-1]; assign gpa = dpa[g-1]; assign gpb = dpb[g-1];
        assign gsa = dsa[g-1]; assign gsb = dsb[g-1]; assign ggb = dgb[g-1];
      end

      wire brk = (g == 0) ? 1'b0 : ggb[g-1];
      wire segend = (OAU_EN && ((((g+1)*SPD) % SEG) == 0) && (g < K-1)) ? 1'b1 : 1'b0;

      // ---- sparse MUX + two packed INT8 MACs per DSP48 -------------------
      wire signed [PW-1:0] prod [0:SPD-1];
      for (l = 0; l < SPD; l = l + 1) begin : gen_dsp
        localparam LI  = g*SPD + l;
        localparam BLK = (LI / MUXW) * MUXW;
        wire [SELW-1:0] sa_eff = mode ? gsa[LI*SELW +: SELW] : ((LI % MUXW));
        wire [SELW-1:0] sb_eff = mode ? gsb[LI*SELW +: SELW] : ((LI % MUXW));
        wire signed [AW-1:0] a_sel, b_sel;
        wire signed [WW-1:0] w_l = gw[LI*WW +: WW];
        sparse_mux #(.MUXW(MUXW), .AW(AW)) u_mux_a (
          .pool (gpa[BLK*AW +: MUXW*AW]), .sel (sa_eff), .out (a_sel));
        sparse_mux #(.MUXW(MUXW), .AW(AW)) u_mux_b (
          .pool (gpb[BLK*AW +: MUXW*AW]), .sel (sb_eff), .out (b_sel));
        assign prod[l] = ((({{(PW-AW){b_sel[AW-1]}}, b_sel} <<< SH)
                          + {{(PW-AW){a_sel[AW-1]}}, a_sel})
                          * {{(PW-WW){w_l[WW-1]}}, w_l});
      end

      // ---- cascade in + group products ------------------------------------
      wire signed [PW-1:0] cin;
      wire signed [ACCW-1:0] Lp, Hp;
      if (g == 0) begin : g_in0
        assign cin = {PW{1'b0}}; assign Lp = {ACCW{1'b0}}; assign Hp = {ACCW{1'b0}};
      end else begin : g_inn
        assign cin = brk ? {PW{1'b0}} : s_r[g-1];
        assign Lp  = brk ? {ACCW{1'b0}} : L_r[g-1];
        assign Hp  = brk ? {ACCW{1'b0}} : H_r[g-1];
      end
      wire signed [PW-1:0] s = cin + prod[0] + ((SPD > 1) ? prod[1] : {PW{1'b0}});

      // ---- OAU split + reduction node -------------------------------------
      wire signed [ACCW-1:0] lsp_s, msp_s;
      oau #(.PW(PW), .LSPW(SH), .ACCW(ACCW)) u_oau (.acc_in(s), .lsp(lsp_s), .msp(msp_s));
      wire signed [ACCW-1:0] Ln = segend ? (Lp + lsp_s) : Lp;
      wire signed [ACCW-1:0] Hn = segend ? (Hp + msp_s) : Hp;
      wire signed [PW-1:0]   sn = segend ? {PW{1'b0}} : s;
      wire signed [ACCW-1:0] rna = Lp + lsp_s;      // reduction node, lane A
      wire signed [ACCW-1:0] rnb = Hp + msp_s;      // reduction node, lane B

      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          s_r[g] <= 0; L_r[g] <= 0; H_r[g] <= 0;
        end else begin
          s_r[g] <= sn; L_r[g] <= Ln; H_r[g] <= Hn;
        end
      end

      // last stage drives the output register
      if (g == K-1) begin : g_out
        wire last_valid = (K > 1) ? wf[K-2] : in_valid;
        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin out_a_r <= 0; out_b_r <= 0; end
          else if (last_valid) begin out_a_r <= rna; out_b_r <= rnb; end
        end
      end
    end
  endgenerate

  // wavefront + output valid (one cycle behind the last capture)
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wf <= 0; out_valid <= 1'b0;
    end else begin
      wf[0] <= in_valid;
      for (dli = 1; dli < K; dli = dli + 1) wf[dli] <= wf[dli-1];
      out_valid <= (K > 1) ? wf[K-2] : wf[0];
    end
  end

  assign out_a = out_a_r;
  assign out_b = out_b_r;

endmodule
