// ============================================================================
//  FlightLLM -- sfu.v  (Special Function Unit)
// ----------------------------------------------------------------------------
//  "SFU handles miscellaneous operations (e.g., Softmax, etc.) besides matrix
//   processing operations."  (paper Sec. 3.1 / 3.3)
//
//  MISC operations (Sec. 3.3):
//    (a) element-wise  : element-add / element-mul             (1 cycle)
//    (b) per-element   : SiLU = x * sigmoid(x)                  (sequenced)
//    (c) two-phase     : Softmax / LayerNorm  (reduction, then an element pass)
//
//  Timing architecture (added after the timing analysis, see reports/timing):
//  the original SFU evaluated its restoring divider (32 steps) and integer
//  square root (16 steps) combinationally, once per element, which made the
//  SFU the design's critical path (~1100 logic levels).  Both are now
//  sequenced: ONE shared bit-serial divider (1 quotient bit per clock) and a
//  bit-serial square root (1 result bit per clock).  The arithmetic is
//  bit-identical to the combinational reference functions, so results do not
//  change; only the latency grows (about 35 cycles per divide).
//
//  Arithmetic is Q8.8 fixed point (16-bit).  exp() uses a 256-entry LUT
//  (distributed ROM); products use 32-bit signed intermediates.
//
//  Handshake: assert `start` + `op` + inputs; wait for `done` (1-cycle pulse);
//  read `out`.
// ============================================================================
`include "defs.vh"

module sfu #(
  parameter DIM = `DIM_V,
  parameter Q   = 8
)(
  input  wire clk,
  input  wire rst_n,
  input  wire [2:0] op,
  input  wire start,
  input  wire signed [DIM*16-1:0] in_a,   // logits / x
  input  wire signed [DIM*16-1:0] in_b,   // second vector (eltwise)
  input  wire signed [15:0] gamma,        // layernorm scale (Q8.8)
  input  wire signed [15:0] beta,         // layernorm shift  (Q8.8)
  output reg  done,
  output reg  signed [DIM*16-1:0] out
);
  localparam OP_ELT_ADD   = 3'd0;
  localparam OP_ELT_MUL   = 3'd1;
  localparam OP_SILU      = 3'd2;
  localparam OP_SOFTMAX   = 3'd3;
  localparam OP_LAYERNORM = 3'd4;

  // ---------------- exp LUT (Q8.8) ----------------------------------------
  // 256 entries: exp(-i/16) * 256 for i in [0,255]  (argument in Q8.8).
  reg signed [15:0] exp_lut [0:255];
  initial $readmemh("rtl/exp_lut.mem", exp_lut);

  // exp of a non-positive Q8.8 argument; index = -x/16, saturating at 255
  function automatic signed [15:0] expf;
    input signed [15:0] x;
    integer ix;
    begin
      ix = -x;
      ix = ix >> 4;                   // argument step 1/16
      if (ix > 255) ix = 255;
      expf = exp_lut[ix];
    end
  endfunction

  // ---------------- FSM states ---------------------------------------------
  localparam S_IDLE    = 5'd0;
  localparam S_ELT     = 5'd1;   // element-wise add / mul (all lanes, 1 cycle)
  localparam S_SIL_A   = 5'd2;   // SiLU: set up the sigmoid divide for lane cnt
  localparam S_SIL_B   = 5'd3;   // SiLU: x * sigmoid(x) for lane cnt
  localparam S_DIV_INIT= 5'd4;   // start the shared bit-serial divider
  localparam S_DIV_RUN = 5'd5;   // one quotient bit per cycle
  localparam S_REDUCE  = 5'd6;   // softmax max / layernorm mean reduction
  localparam S_PASS1   = 5'd7;   // exp (softmax) or centre (layernorm)
  localparam S_PASS2   = 5'd8;   // divide by sum (softmax) or scale (layernorm)
  localparam S_SM_STORE= 5'd9;   // store softmax quotient for lane cnt
  localparam S_SQ_INIT = 5'd10;  // start the bit-serial square root
  localparam S_SQ_RUN  = 5'd11;  // one root bit per cycle
  localparam S_LN_DIV  = 5'd12;  // rstd = 1 / (sqrt(var+1)+1) setup
  localparam S_LN_RSTD = 5'd13;  // latch rstd
  localparam S_FIN     = 5'd14;  // raise done

  reg [4:0]  state, ret_state;
  reg [2:0]  op_r;
  reg [5:0]  cnt;
  reg signed [31:0] red_sum, red_sumsq;
  reg signed [15:0] red_max;
  reg signed [15:0] mean, rstd;
  reg signed [31:0] t_a, t_b;

  // ---------------- shared bit-serial divider (restoring, 32 steps) --------
  reg [31:0] dv_a, dv_b, dv_r, dv_q;
  reg [4:0]  dv_i;
  wire [31:0] dv_rsh = {dv_r[30:0], dv_a[dv_i]};

  // ---------------- bit-serial integer square root (16 steps) --------------
  reg [31:0] sq_v;
  reg [15:0] sq_res;
  reg [33:0] sq_acc;
  reg [3:0]  sq_i;
  wire [33:0] sq_t     = (sq_acc << 2) | ((sq_v >> (2*sq_i)) & 34'h3);
  wire [33:0] sq_trial = ({18'd0, sq_res} << 1) + 34'd1;

  integer k;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; ret_state <= S_IDLE; op_r <= 0; cnt <= 0;
      done <= 1'b0; out <= 0;
      red_sum <= 0; red_sumsq <= 0; red_max <= 0; mean <= 0; rstd <= 0;
      dv_a <= 0; dv_b <= 0; dv_r <= 0; dv_q <= 0; dv_i <= 0;
      sq_v <= 0; sq_res <= 0; sq_acc <= 0; sq_i <= 0;
    end else begin
      done <= 1'b0;

      case (state)

        // ---------------- idle / dispatch ---------------------------------
        S_IDLE: begin
          if (start) begin
            op_r <= op;
            case (op)
              OP_ELT_ADD, OP_ELT_MUL: state <= S_ELT;
              OP_SILU:                begin cnt <= 0; state <= S_SIL_A; end
              default:                begin      // softmax / layernorm
                state <= S_REDUCE; cnt <= 0;
                red_sum <= 0; red_sumsq <= 0;
                red_max <= in_a[15:0];
              end
            endcase
          end
        end

        // ---------------- element-wise ------------------------------------
        S_ELT: begin
          for (k = 0; k < DIM; k = k + 1) begin
            if (op_r == OP_ELT_ADD)
              out[k*16 +: 16] <= $signed(in_a[k*16 +: 16]) + $signed(in_b[k*16 +: 16]);
            else begin
              t_a = $signed(in_a[k*16 +: 16]);
              t_b = $signed(in_b[k*16 +: 16]);
              out[k*16 +: 16] <= (t_a * t_b) >>> Q;
            end
          end
          done <= 1'b1; state <= S_IDLE;
        end

        // ---------------- SiLU, one lane at a time -------------------------
        // sigmoid(x) = udiv(65536, 256+e)  for x >= 0, e = exp(-x)
        //            = udiv(256*e, 256+e)  for x <  0, e = exp(x)
        S_SIL_A: begin : silu_a
          reg signed [15:0] x, e;
          x = $signed(in_a[cnt*16 +: 16]);
          if (x >= 0) begin
            e = expf(-x);
            dv_a <= 32'd65536;
            dv_b <= 32'd256 + e;
          end else begin
            e = expf(x);
            dv_a <= 32'd256 * e;
            dv_b <= 32'd256 + e;
          end
          ret_state <= S_SIL_B;
          state     <= S_DIV_INIT;
        end

        S_SIL_B: begin
          t_a = $signed(in_a[cnt*16 +: 16]);
          t_b = $signed(dv_q[15:0]);             // sigmoid, sign-extended
          out[cnt*16 +: 16] <= (t_a * t_b) >>> Q;
          if (cnt == DIM-1) state <= S_FIN;
          else begin cnt <= cnt + 1; state <= S_SIL_A; end
        end

        // ---------------- shared divider ----------------------------------
        S_DIV_INIT: begin
          dv_r <= 32'd0; dv_q <= 32'd0; dv_i <= 5'd31;
          state <= S_DIV_RUN;
        end

        S_DIV_RUN: begin                          // one quotient bit / cycle
          if (dv_rsh >= dv_b) begin
            dv_r <= dv_rsh - dv_b;
            dv_q[dv_i] <= 1'b1;
          end else
            dv_r <= dv_rsh;
          if (dv_i == 5'd0) state <= ret_state;
          else              dv_i <= dv_i - 5'd1;
        end

        // ---------------- reductions (one lane per cycle) -----------------
        S_REDUCE: begin
          if (cnt < DIM) begin
            if (op_r == OP_SOFTMAX) begin
              if ($signed(in_a[cnt*16 +: 16]) > red_max)
                red_max <= in_a[cnt*16 +: 16];
            end else begin
              red_sum <= red_sum + $signed(in_a[cnt*16 +: 16]);
            end
            cnt <= cnt + 1;
          end else begin
            if (op_r == OP_SOFTMAX) red_sum <= 0;   // reuse as exp-sum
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
          end else begin
            state <= (op_r == OP_LAYERNORM) ? S_SQ_INIT : S_PASS2;
            cnt <= 0;
          end
        end

        S_PASS2: begin
          if (op_r == OP_SOFTMAX) begin
            // out[cnt] = udiv({out[cnt], 8'b0}, red_sum)
            dv_a <= {out[cnt*16 +: 16], 8'b0};
            dv_b <= red_sum;
            ret_state <= S_SM_STORE;
            state <= S_DIV_INIT;
          end else begin
            t_a = $signed(out[cnt*16 +: 16]);
            out[cnt*16 +: 16] <= ((((t_a * rstd) >>> Q) * gamma) >>> Q) + beta;
            if (cnt == DIM-1) state <= S_FIN;
            else cnt <= cnt + 1;
          end
        end

        S_SM_STORE: begin
          out[cnt*16 +: 16] <= dv_q[15:0];
          if (cnt == DIM-1) state <= S_FIN;
          else begin cnt <= cnt + 1; state <= S_PASS2; end
        end

        // ---------------- layernorm scale ---------------------------------
        // rstd = udiv(65536, isqrt(var/DIM + 1) + 1)
        S_SQ_INIT: begin
          sq_v   <= red_sumsq / DIM + 1;
          sq_res <= 16'd0; sq_acc <= 34'd0; sq_i <= 4'd15;
          state  <= S_SQ_RUN;
        end

        S_SQ_RUN: begin                           // one root bit / cycle
          if (sq_t >= sq_trial) begin
            sq_acc <= sq_t - sq_trial;
            sq_res <= {sq_res[14:0], 1'b1};
          end else begin
            sq_acc <= sq_t;
            sq_res <= {sq_res[14:0], 1'b0};
          end
          if (sq_i == 4'd0) state <= S_LN_DIV;
          else              sq_i  <= sq_i - 4'd1;
        end

        S_LN_DIV: begin
          dv_a <= 32'd65536;
          dv_b <= {16'd0, sq_res} + 32'd1;
          ret_state <= S_LN_RSTD;
          state <= S_DIV_INIT;
        end

        S_LN_RSTD: begin
          rstd <= dv_q[15:0];
          cnt <= 0;
          state <= S_PASS2;
        end

        S_FIN: begin
          done <= 1'b1; state <= S_IDLE;
        end

        default: state <= S_IDLE;
      endcase
    end
  end

endmodule
