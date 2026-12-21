// Reference copy of the ORIGINAL combinational SFU (pre-timing-fix), used only by
// tb/tb_sfu_equiv.v to prove the sequenced SFU is bit-identical in the valid range.
// ============================================================================
//  FlightLLM -- sfu.v  (Special Function Unit)
// ----------------------------------------------------------------------------
//  "SFU handles miscellaneous operations (e.g., Softmax, etc.) besides matrix
//  processing operations."  (paper Sec. 3.1 / 3.3)
//
//  MISC operations are two classes (Sec. 3.3):
//    (a) element-wise  : element-add / element-mul / SiLU   (1-cycle datapath)
//    (b) two-phase     : Softmax / LayerNorm  (a reduction to derive one or
//                        more parameters, then an element-wise pass)
//
//  The FSM below plays the role of the SFU's instruction / micro-op
//  controller; the combinational blocks are the MISC ALU and the reduction
//  unit.  Arithmetic is Q8.8 fixed point (16-bit); exp() uses a small on-chip
//  LUT (distributed ROM), matching the paper's note that softmax/layernorm run
//  in higher precision than the INT8 datapath.  All products are computed in
//  32-bit signed intermediate precision to avoid truncation.
//
//  Handshake: assert `start` + `op` + inputs; wait for `done`; read `out`.
// ============================================================================
`include "defs.vh"

module sfu #(
  parameter DIM = 4,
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

  output reg done,
  output reg signed [DIM*16-1:0] out
);

  localparam OP_ELT_ADD   = 3'd0;
  localparam OP_ELT_MUL   = 3'd1;
  localparam OP_SILU      = 3'd2;
  localparam OP_SOFTMAX   = 3'd3;
  localparam OP_LAYERNORM = 3'd4;

  // ---------------- exp LUT (Q8.8) ----------------------------------------
  // 256 entries: exp(-i/16) * 256  for i in [0,255]  (argument in Q8.8).
  reg signed [15:0] exp_lut [0:255];
  integer ei;
  initial $readmemh("rtl/exp_lut.mem", exp_lut);

  // ---------------- helpers (synthesizable, fixed loops) ------------------
  function automatic [31:0] udiv;            // unsigned restoring division
    input [31:0] a, b;
    integer i;
    reg [31:0] q, r;
    begin
      q = 0; r = 0;
      for (i = 31; i >= 0; i = i - 1) begin
        r = {r[30:0], a[i]};
        if (r >= b) begin r = r - b; q[i] = 1'b1; end
      end
      udiv = q;
    end
  endfunction

  function automatic [15:0] isqrt;           // integer sqrt (16 iterations)
    input [31:0] v;
    integer i;
    reg [15:0] res;
    reg [33:0] acc;
    begin
      res = 0; acc = 0;
      for (i = 15; i >= 0; i = i - 1) begin
        acc = (acc << 2) | ((v >> (2*i)) & 32'h3);
        if (acc >= ((res << 1) + 1)) begin
          acc = acc - ((res << 1) + 1);
          res = (res << 1) + 1;
        end else
          res = res << 1;
      end
      isqrt = res;
    end
  endfunction

  function automatic signed [15:0] expf;     // exp of non-positive arg (Q8.8)
    input signed [15:0] x;
    reg [7:0] idx;
    begin
      idx = (-x >> 4);                        // argument step 1/16
      if (idx > 255) idx = 255;
      expf = exp_lut[idx];
    end
  endfunction

  function automatic signed [15:0] sigmoidf; // sigmoid via exp LUT + divide
    input signed [15:0] x;
    reg signed [15:0] e;
    begin
      if (x >= 0) begin
        e = expf(-x);
        sigmoidf = udiv(32'd65536, 32'd256 + e);
      end else begin
        e = expf(x);
        sigmoidf = udiv(32'd256 * e, 32'd256 + e);
      end
    end
  endfunction

  // ---------------- FSM ----------------------------------------------------
  localparam S_IDLE   = 2'd0;
  localparam S_REDUCE = 2'd1;
  localparam S_PASS1  = 2'd2;
  localparam S_PASS2  = 2'd3;

  reg [1:0] state;
  reg [5:0] cnt;
  reg signed [31:0] red_sum, red_sumsq;
  reg signed [15:0] red_max;
  reg signed [15:0] mean, rstd;

  // 32-bit signed intermediates for full-precision products
  reg signed [31:0] t_a, t_b;

  integer k;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; done <= 1'b0; cnt <= 0;
      red_sum <= 0; red_sumsq <= 0; red_max <= 0;
      mean <= 0; rstd <= 0; out <= 0;
    end else begin
      case (state)

        S_IDLE: begin
          done <= 1'b0;
          if (start) begin
            case (op)
              OP_ELT_ADD: begin
                for (k = 0; k < DIM; k = k + 1)
                  out[k*16 +: 16] <= $signed(in_a[k*16 +: 16]) +
                                     $signed(in_b[k*16 +: 16]);
                done <= 1'b1;
              end
              OP_ELT_MUL: begin
                for (k = 0; k < DIM; k = k + 1) begin
                  t_a = $signed(in_a[k*16 +: 16]);
                  t_b = $signed(in_b[k*16 +: 16]);
                  out[k*16 +: 16] <= (t_a * t_b) >>> Q;
                end
                done <= 1'b1;
              end
              OP_SILU: begin
                for (k = 0; k < DIM; k = k + 1) begin
                  t_a = $signed(in_a[k*16 +: 16]);
                  t_b = sigmoidf(in_a[k*16 +: 16]);
                  out[k*16 +: 16] <= (t_a * t_b) >>> Q;
                end
                done <= 1'b1;
              end
              default: begin   // softmax / layernorm : reduction pass
                state <= S_REDUCE; cnt <= 0;
                red_sum <= 0; red_sumsq <= 0;
                red_max <= in_a[15:0];
              end
            endcase
          end
        end

        S_REDUCE: begin
          if (cnt < DIM) begin
            if (op == OP_SOFTMAX) begin
              if ($signed(in_a[cnt*16 +: 16]) > red_max)
                red_max <= in_a[cnt*16 +: 16];
            end else
              red_sum <= red_sum + $signed(in_a[cnt*16 +: 16]);
            cnt <= cnt + 1;
          end else begin
            if (op == OP_SOFTMAX) begin
              red_sum <= 0;            // reuse as exp-sum accumulator
            end else
              mean <= red_sum / DIM;   // layernorm mean
            state <= S_PASS1; cnt <= 0;
          end
        end

        S_PASS1: begin
          if (cnt < DIM) begin
            if (op == OP_SOFTMAX) begin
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
            if (op == OP_LAYERNORM) begin
              // rstd = 1/sqrt(var + eps) in Q8.8 ; eps = 1
              rstd <= udiv(32'd65536, isqrt(red_sumsq / DIM + 1) + 1);
            end
            state <= S_PASS2; cnt <= 0;
          end
        end

        S_PASS2: begin
          if (cnt < DIM) begin
            if (op == OP_SOFTMAX)
              out[cnt*16 +: 16] <= udiv({out[cnt*16 +: 16], 8'b0}, red_sum);
            else begin
              t_a = $signed(out[cnt*16 +: 16]);
              out[cnt*16 +: 16] <= ((((t_a * rstd) >>> Q) * gamma) >>> Q) + beta;
            end
            cnt <= cnt + 1;
          end else begin
            state <= S_IDLE; done <= 1'b1;
          end
        end

      endcase
    end
  end

endmodule
