// ============================================================================
//  FlightLLM -- flightllm_core.v  (a single computing core)
// ----------------------------------------------------------------------------
//  "The components of each core include the unified Matrix Processing Engine
//  (MPE), Memory Management Unit (MMU), Special Function Unit (SFU), and
//  Instruction Scheduler."  (paper Sec. 3.1)
//
//  This module instantiates all four, plus the on-chip buffers (weight /
//  activation / global).  A small datapath controller executes the decoded
//  ISA (LD/ST/MM/MV/MISC/SYS) -- it is the "schedule different hardware
//  units" half of the instruction scheduler.
//
//  The decode-stage dataflow implemented here is the paper's "always-on-chip
//  decode": the activation vector produced by an MV is kept on-chip and fed
//  straight into the SFU (MISC), only written back to off-chip memory at the
//  end of the inference (Sec. 4.1).
// ============================================================================
`include "defs.vh"

module flightllm_core #(
  parameter N_J      = `N_J,     // weight rows in parallel
  parameter DIM_K    = `DIM_K,   // reduction length per pass
  parameter WBUFSZ   = 2,
  parameter ABUFSZ   = 2,
  parameter GBUFSZ   = 2,
  parameter PROG_DEPTH = 16
)(
  input  wire clk,
  input  wire rst_n,

  // ---- host / task-scheduler interface --------------------------------
  input  wire        start,
  output reg         done,

  // ---- program load -----------------------------------------------
  input  wire [63:0] prog_data,
  input  wire        prog_we,
  input  wire [$clog2(PROG_DEPTH)-1:0] prog_addr,

  // ---- off-chip memory interface (memory controller) -----------------
  output reg         rd_en,
  output reg         wr_en,
  output reg  [31:0] mem_addr,
  input  wire [255:0] rd_data,
  input  wire        rd_valid,
  output reg  [255:0] wr_data,
  input  wire        req_ack      // arbiter grant: request accepted this cycle
);

  localparam WW   = `WW;
  localparam AW   = `AW;
  localparam ACCW = `ACCW;
  localparam W_W  = N_J * DIM_K * WW;   // 256
  localparam A_W  = DIM_K * AW;         // 64
  localparam G_W  = N_J * ACCW;         // 128
  localparam SFU_W= N_J * 16;           // 64
  localparam PAD_W = 256 - G_W;         // zero-pad to memory word width

  // ========================== buffers =====================================
  reg [W_W-1:0] wbuf [0:WBUFSZ-1];
  reg [A_W-1:0] abuf [0:ABUFSZ-1];
  reg [G_W-1:0] gbuf [0:GBUFSZ-1];

  // ========================== instruction scheduler =======================
  wire [3:0]  op;
  wire [31:0] iaddr;
  wire [7:0]  itid;
  wire [7:0]  iparam;
  wire        instr_valid;
  reg         sched_advance;

  instruction_scheduler #(.PROG_DEPTH(PROG_DEPTH)) u_sched (
    .clk(clk), .rst_n(rst_n),
    .start(start), .advance(sched_advance), .done(done),
    .prog_data(prog_data), .prog_we(prog_we), .prog_addr(prog_addr),
    .op(op), .addr(iaddr), .tid(itid), .param(iparam), .instr_valid(instr_valid)
  );

  // ========================== MPE =========================================
  reg         mpe_mode, mpe_accum_rst, mpe_accum_en;
  reg  [A_W-1:0] mpe_act_a, mpe_act_b;
  reg  [W_W-1:0] mpe_w;
  wire [G_W-1:0] mpe_out_a, mpe_out_b;

  mpe #(.N_J(N_J), .DIM_K(DIM_K)) u_mpe (
    .clk(clk), .rst_n(rst_n),
    .mode(mpe_mode), .accum_rst(mpe_accum_rst), .accum_en(mpe_accum_en),
    .act_a(mpe_act_a), .act_b(mpe_act_b), .w(mpe_w),
    .group_break({N_J*`K{1'b0}}),
    .sel_a({N_J*DIM_K*`SELW{1'b0}}),
    .sel_b({N_J*DIM_K*`SELW{1'b0}}),
    .out_a(mpe_out_a), .out_b(mpe_out_b)
  );

  // ========================== MMU =========================================
  reg  [N_J*DIM_K*8-1:0] mmu_packed;
  reg  [1:0]             mmu_width;
  reg                    mmu_sign;
  reg  signed [7:0]      mmu_scale;
  reg                    mmu_deq_valid;
  wire signed [N_J*DIM_K*8-1:0] mmu_w_int8;
  wire               mmu_w_valid;

  mmu #(.BW(8), .NCH(N_J*DIM_K)) u_mmu (
    .clk(clk), .rst_n(rst_n),
    .w_packed(mmu_packed), .width(mmu_width), .sign(mmu_sign),
    .scale(mmu_scale), .deq_valid(mmu_deq_valid),
    .deq_ready(), .w_int8(mmu_w_int8), .w_valid(mmu_w_valid),
    .base_addr(0), .offset(0), .eff_addr(), .channel()
  );

  // ========================== SFU =========================================
  reg        sfu_start;
  reg  [2:0] sfu_op;
  reg  [SFU_W-1:0] sfu_in;
  wire       sfu_done;
  wire [SFU_W-1:0] sfu_out;

  sfu #(.DIM(N_J)) u_sfu (
    .clk(clk), .rst_n(rst_n),
    .op(sfu_op), .start(sfu_start),
    .in_a(sfu_in), .in_b({SFU_W{1'b0}}),
    .gamma(16'd256), .beta(16'd0),
    .done(sfu_done), .out(sfu_out)
  );

  // ========================== datapath controller FSM =====================
  localparam S_IDLE      = 4'd0;
  localparam S_LD_ISSUE  = 4'd1;
  localparam S_LD_CAP    = 4'd2;
  localparam S_LD_DEQ    = 4'd3;
  localparam S_MV_GO     = 4'd4;
  localparam S_MV_W1     = 4'd5;
  localparam S_MV_W2     = 4'd6;
  localparam S_MV_CAP    = 4'd7;
  localparam S_MISC_GO   = 4'd8;
  localparam S_MISC_WAIT = 4'd9;
  localparam S_ST_GO     = 4'd10;
  localparam S_ADVANCE   = 4'd11;
  localparam S_NEXT      = 4'd12;   // let the PC update settle before dispatch
  localparam S_LD_REQ    = 4'd13;   // hold read request until granted
  localparam S_ST_REQ    = 4'd14;   // hold write request until granted

  reg [3:0] state;
  integer k;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      rd_en <= 0; wr_en <= 0; mem_addr <= 0; wr_data <= 0;
      sched_advance <= 0;
      mpe_accum_rst <= 1; mpe_accum_en <= 0; mpe_mode <= 0;
      mpe_act_a <= 0; mpe_act_b <= 0; mpe_w <= 0;
      mmu_deq_valid <= 0; mmu_width <= 2'd3; mmu_sign <= 1; mmu_scale <= 8'sd16;
      sfu_start <= 0; sfu_op <= 0; sfu_in <= 0;
      for (k = 0; k < WBUFSZ; k = k + 1) wbuf[k] <= 0;
      for (k = 0; k < ABUFSZ; k = k + 1) abuf[k] <= 0;
      for (k = 0; k < GBUFSZ; k = k + 1) gbuf[k] <= 0;
    end else begin
      // defaults
      sched_advance <= 0;
      rd_en <= 0; wr_en <= 0;
      mmu_deq_valid <= 0;
      sfu_start <= 0;

      case (state)
        S_IDLE: begin
          if (instr_valid) begin
            case (op)
              `OP_LD:   state <= S_LD_ISSUE;
              `OP_MV:   state <= S_MV_GO;
              `OP_MM:   state <= S_MV_GO;      // MM runs as MV over row tiles
              `OP_MISC: state <= S_MISC_GO;
              `OP_ST:   state <= S_ST_GO;
              `OP_SYS:  state <= S_ADVANCE;
              default:  state <= S_ADVANCE;
            endcase
          end
        end

        // ---------- LD : issue off-chip read ----------
        S_LD_ISSUE: begin
          rd_en <= 1; mem_addr <= iaddr;
          state <= S_LD_REQ;
        end

        // ---------- LD : hold the request until the memory port grants it ----
        S_LD_REQ: begin
          if (req_ack) begin
            rd_en <= 1'b0;
            state <= S_LD_CAP;
          end else
            rd_en <= 1'b1;
        end

        // ---------- LD : capture the returned word ----------
        S_LD_CAP: begin
          if (rd_valid) begin
            if (iparam[0] == 1'b0) begin
              // weight path -> streams through MMU dequant banks
              mmu_packed <= rd_data;
              mmu_width  <= 2'd3;        // 8-bit (demo uses INT8 weights)
              mmu_sign   <= 1'b1;
              mmu_scale  <= 8'sd16;      // 2^SHIFT -> exact passthrough
              mmu_deq_valid <= 1'b1;
              state <= S_LD_DEQ;
            end else begin
              // activation path -> direct (activations stay INT8)
              abuf[itid[0]] <= rd_data[A_W-1:0];
              state <= S_ADVANCE;
            end
          end
        end

        S_LD_DEQ: begin
          if (mmu_w_valid) begin
            wbuf[itid[0]] <= mmu_w_int8;
            state <= S_ADVANCE;
          end
        end

        // ---------- MV / MM : run the MPE ----------
        //   c1: reset accumulator + present act/w tiles
        //   c2: deassert reset (MPE latches partial = dot products)
        //   c3: wait for the accumulator register to settle
        //   c4: capture result into the global buffer
        S_MV_GO: begin
          mpe_mode <= 1'b0;              // dense
          mpe_accum_rst <= 1'b1;
          mpe_accum_en   <= 1'b0;
          mpe_act_a <= abuf[iparam[0]];
          mpe_act_b <= {A_W{1'b0}};
          mpe_w     <= wbuf[itid[0]];
          state <= S_MV_W1;
        end

        S_MV_W1: begin
          mpe_accum_rst <= 1'b0;
          state <= S_MV_W2;
        end

        S_MV_W2: begin
          state <= S_MV_CAP;
        end

        S_MV_CAP: begin
          gbuf[itid[0]] <= mpe_out_a;
          state <= S_ADVANCE;
        end

        // ---------- MISC : run the SFU ----------
        S_MISC_GO: begin
          sfu_op <= iparam[2:0];
          for (k = 0; k < N_J; k = k + 1)
            sfu_in[k*16 +: 16] <= gbuf[itid[0]][k*ACCW +: 16];
          sfu_start <= 1'b1;
          state <= S_MISC_WAIT;
        end

        S_MISC_WAIT: begin
          if (sfu_done) begin
            for (k = 0; k < N_J; k = k + 1)
              gbuf[itid[0]][k*ACCW +: ACCW] <= {{ACCW-16{sfu_out[k*16 + 15]}},
                                                 sfu_out[k*16 +: 16]};
            state <= S_ADVANCE;
          end
        end

        // ---------- ST : write result back off-chip ----------
        S_ST_GO: begin
          wr_en <= 1'b1; mem_addr <= iaddr;
          wr_data <= {{PAD_W{1'b0}}, gbuf[itid[0]]};
          state <= S_ST_REQ;
        end

        // ---------- ST : hold the write until the memory port grants it ------
        S_ST_REQ: begin
          if (req_ack) begin
            wr_en <= 1'b0;
            state <= S_ADVANCE;
          end else
            wr_en <= 1'b1;
        end

        // ---------- step the instruction scheduler ----------
        S_ADVANCE: begin
          sched_advance <= 1'b1;
          state <= S_NEXT;     // give the PC a cycle to update before re-dispatch
        end

        S_NEXT: begin
          state <= S_IDLE;
        end

        default: state <= S_IDLE;

      endcase
    end
  end

endmodule
