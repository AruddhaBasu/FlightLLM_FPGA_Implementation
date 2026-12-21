// ============================================================================
//  FlightLLM -- sfu_pipe.v  (Special Function Unit, pipelined)
// ----------------------------------------------------------------------------
//  Drop-in replacement for sfu.v with two architectural changes:
//
//   1. SiLU no longer divides.  sigmoid(x) only ever divides by (256 + e) with
//      e = exp(-|x|) in [0,256], so the quotient fits a 257-entry table.  Two
//      exact tables (rtl/sigmoid_pos.mem, rtl/sigmoid_neg.mem) hold
//      floor(65536/(256+e)) and floor(256*e/(256+e)) -- bit-identical to the
//      division the old unit performed, and all DIM lanes now evaluate in a
//      single cycle instead of one divide per lane.
//
//   2. Softmax and LayerNorm use div_pipe, the unrolled pipelined divider
//      (rtl/div_pipe.v): one division per cycle with a fixed latency.  The old
//      unit ran a 32-iteration restoring loop per lane.
//
//  Everything else (fixed-point format, rounding, accumulation) is unchanged;
//  tb/tb_sfu_pipe.v checks bit-exactness against tb/ref/sfu_comb_ref.v.
// ============================================================================
`include "defs.vh"

module sfu_pipe #(
  parameter DIM = `DIM_V,
  parameter Q   = 8
)(
  input  wire clk,
  input  wire rst_n,
  input  wire [2:0] op,
  input  wire start,
  input  wire signed [DIM*16-1:0] in_a,
  input  wire signed [DIM*16-1:0] in_b,
  input  wire signed [15:0] gamma,
  input  wire signed [15:0] beta,
  output reg  done,
  output reg  signed [DIM*16-1:0] out
);
  localparam OP_ELT_ADD   = 3'd0;
  localparam OP_ELT_MUL   = 3'd1;
  localparam OP_SILU      = 3'd2;
  localparam OP_SOFTMAX   = 3'd3;
  localparam OP_LAYERNORM = 3'd4;

  localparam DW = 24;                     // divider width
  localparam DL = DW - 2;                 // measured divider latency

  // ---------------- exp / sigmoid tables ------------------------------------
  reg signed [15:0] exp_lut [0:255];
  reg        [15:0] sig_pos [0:256];
  reg        [15:0] sig_neg [0:256];
  initial begin
    $readmemh("rtl/exp_lut.mem", exp_lut);
    $readmemh("rtl/sigmoid_pos.mem", sig_pos);
    $readmemh("rtl/sigmoid_neg.mem", sig_neg);
  end

  function automatic signed [15:0] expf;      // exp of a non-positive Q8.8 arg
    input signed [15:0] x;
    integer ix;
    begin
      ix = -x;
      ix = ix >> 4;
      if (ix > 255) ix = 255;
      expf = exp_lut[ix];
    end
  endfunction

  // ---------------- FSM ------------------------------------------------------
  localparam S_IDLE    = 4'd0;
  localparam S_ELT     = 4'd1;
  localparam S_REDUCE  = 4'd2;
  localparam S_PASS1   = 4'd3;
  localparam S_DIV     = 4'd4;
  localparam S_COLLECT = 4'd5;
  localparam S_SQ_A    = 4'd6;
  localparam S_SQ_B    = 4'd7;
  localparam S_LN_DIV  = 4'd8;
  localparam S_LN_RSTD = 4'd9;
  localparam S_APPLY   = 4'd10;
  localparam S_WAIT    = 4'd11;
  localparam S_FIN     = 4'd12;

  reg [3:0]  state, ret_state;
  reg [2:0]  op_r;
  reg [5:0]  cnt, wait_n;
  reg signed [31:0] red_sum, red_sumsq;
  reg signed [15:0] red_max, mean, rstd;
  reg signed [31:0] t_a, t_b;

  // divider interface
  reg  [DW-1:0] dv_a, dv_b;
  reg           dv_valid;
  wire [DW-1:0] dv_q;
  wire          dv_out_valid;

  div_pipe #(.W(DW)) u_div (
    .clk(clk), .rst_n(rst_n), .a(dv_a), .b(dv_b),
    .in_valid(dv_valid), .q(dv_q), .out_valid(dv_out_valid));

  // square-root state (bit-serial, 2 cycles per result bit)
  reg [31:0] sq_v;
  reg [15:0] sq_res, sq_res_ge, sq_res_no;
  reg [33:0] sq_acc, sq_acc2, sq_trial;
  reg [3:0]  sq_i;
  reg        sq_ge;

  integer k;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; ret_state <= S_IDLE; op_r <= 0; cnt <= 0; wait_n <= 0;
      done <= 1'b0; out <= 0;
      red_sum <= 0; red_sumsq <= 0; red_max <= 0; mean <= 0; rstd <= 0;
      dv_a <= 0; dv_b <= 0; dv_valid <= 1'b0;
      sq_v <= 0; sq_res <= 0; sq_acc <= 0; sq_i <= 0;
    end else begin
      done <= 1'b0;
      dv_valid <= 1'b0;

      case (state)
        S_IDLE: begin
          if (start) begin
            op_r <= op;
            case (op)
              OP_ELT_ADD, OP_ELT_MUL, OP_SILU: state <= S_ELT;
              OP_SOFTMAX: begin
                state <= S_REDUCE; cnt <= 0; red_max <= in_a[15:0];
              end
              default: begin
                state <= S_REDUCE; cnt <= 0; red_sum <= 0;
              end
            endcase
          end
        end

        // ---- element-wise, all lanes in one cycle --------------------------
        S_ELT: begin
          for (k = 0; k < DIM; k = k + 1) begin
            if (op_r == OP_ELT_ADD)
              out[k*16 +: 16] <= $signed(in_a[k*16 +: 16]) + $signed(in_b[k*16 +: 16]);
            else if (op_r == OP_ELT_MUL) begin
              t_a = $signed(in_a[k*16 +: 16]);
              t_b = $signed(in_b[k*16 +: 16]);
              out[k*16 +: 16] <= (t_a * t_b) >>> Q;
            end else begin                       // SiLU via the sigmoid tables
              t_a = $signed(in_a[k*16 +: 16]);
              if (t_a >= 0)
                t_b = sig_pos[expf(-t_a)];
              else
                t_b = sig_neg[expf(t_a)];
              out[k*16 +: 16] <= (t_a * t_b) >>> Q;
            end
          end
          state <= S_FIN;
        end

        // ---- softmax max / layernorm sum -----------------------------------
        S_REDUCE: begin
          if (cnt < DIM) begin
            if (op_r == OP_SOFTMAX) begin
              if ($signed(in_a[cnt*16 +: 16]) > red_max)
                red_max <= in_a[cnt*16 +: 16];
            end else
              red_sum <= red_sum + $signed(in_a[cnt*16 +: 16]);
            cnt <= cnt + 1;
          end else begin
            if (op_r == OP_SOFTMAX) red_sum <= 0;
            else                    mean <= red_sum / DIM;
            state <= S_PASS1; cnt <= 0;
          end
        end

        S_PASS1: begin
          if (cnt < DIM) begin
            if (op_r == OP_SOFTMAX) begin
              t_a = expf($signed(in_a[cnt*16 +: 16]) - red_max);
              out[cnt*16 +: 16] <= t_a;
              red_sum <= red_sum + t_a;
            end else begin
              t_a = $signed(in_a[cnt*16 +: 16]) - mean;
              out[cnt*16 +: 16] <= t_a;
              red_sumsq <= red_sumsq + (t_a * t_a);
            end
            cnt <= cnt + 1;
          end else if (op_r == OP_SOFTMAX) begin
            state <= S_DIV; cnt <= 0;       // stream the normalisation divides
          end else begin
            state <= S_SQ_A; cnt <= 0;
            sq_v <= red_sumsq / DIM + 1;
            sq_res <= 0; sq_acc <= 0; sq_i <= 4'd15;
          end
        end

        // ---- softmax: one division per cycle, results collected in order ----
        S_DIV: begin
          if (cnt < DIM) begin
            dv_a <= {out[cnt*16 +: 16], 8'b0};
            dv_b <= red_sum;
            dv_valid <= 1'b1;
            cnt <= cnt + 1;
          end else begin
            wait_n <= DL - DIM + 1;
            state <= S_WAIT;
          end
        end

        S_COLLECT: begin
          if (dv_out_valid) begin
            out[cnt*16 +: 16] <= dv_q[15:0];
            if (cnt == DIM-1) state <= S_FIN;
            else cnt <= cnt + 1;
          end
        end

        // ---- layernorm square root (2 cycles per result bit) ---------------
        S_SQ_A: begin
          sq_acc2  <= (sq_acc << 2) | ((sq_v >> (2*sq_i)) & 34'h3);
          sq_trial <= ({18'd0, sq_res} << 1) + 34'd1;
          sq_ge    <= (((sq_acc << 2) | ((sq_v >> (2*sq_i)) & 34'h3)) >= (({18'd0, sq_res} << 1) + 34'd1));
          state    <= S_SQ_B;
        end

        S_SQ_B: begin
          sq_acc <= sq_ge ? (sq_acc2 - sq_trial) : sq_acc2;
          sq_res <= sq_ge ? (sq_res << 1) + 16'd1 : (sq_res << 1);
          if (sq_i == 4'd0) state <= S_LN_DIV;
          else begin sq_i <= sq_i - 4'd1; state <= S_SQ_A; end
        end

        S_LN_DIV: begin
          dv_a <= 32'd65536; dv_b <= {16'd0, sq_res} + 32'd1;
          dv_valid <= 1'b1;
          wait_n <= DL + 2;
          state <= S_WAIT;
        end

        S_LN_RSTD: begin
          rstd <= dv_q[15:0]; cnt <= 0; state <= S_APPLY;
        end

        S_APPLY: begin
          if (cnt < DIM) begin
            t_a = $signed(out[cnt*16 +: 16]);
            out[cnt*16 +: 16] <= ((((t_a * rstd) >>> Q) * gamma) >>> Q) + beta;
            cnt <= cnt + 1;
          end else state <= S_FIN;
        end

        // ---- fixed-latency wait, then continue -----------------------------
        S_WAIT: begin
          if (wait_n == 0) begin
            if (ret_mode) begin
              cnt <= 0;
              state <= S_COLLECT;          // softmax normalisation
            end else
              state <= S_LN_RSTD;          // layernorm reciprocal
          end else
            wait_n <= wait_n - 1;
        end

        S_FIN: begin
          done <= 1'b1; state <= S_IDLE;
        end

        default: state <= S_IDLE;
      endcase
    end
  end

  // which consumer the wait state serves (1 = softmax collect, 0 = layernorm)
  reg ret_mode;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) ret_mode <= 1'b0;
    else if (state == S_DIV) ret_mode <= 1'b1;
    else if (state == S_LN_DIV) ret_mode <= 1'b0;
  end

endmodule
