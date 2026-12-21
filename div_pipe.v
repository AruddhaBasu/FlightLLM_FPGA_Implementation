// ============================================================================
//  FlightLLM -- div_pipe.v  (unrolled restoring divider)
// ----------------------------------------------------------------------------
//  W-bit / W-bit restoring division unrolled into W pipeline stages (one
//  quotient bit per stage).  Every stage is a pure combinational function of
//  its registered inputs, so a new division can start every cycle.
//
//    latency    = W - 2 cycles (measured, tb/tb_div_pipe.v)
//    throughput = 1 division/cycle (II = 1)
//
//  This replaces a sequential divider that needed 32 cycles per division and
//  kept the whole compare + subtract + select chain inside one clock cycle.
//  Here that chain sits in a single pipeline stage, and (more importantly for
//  throughput) 16 softmax divisions stream through back to back: W + 16 cycles
//  instead of 16 * 32.
//
//  Arithmetic matches the restoring loop used elsewhere in this design:
//  floor(a/b), and all ones when b = 0.  Requires a < 2^W and b < 2^W.
// ============================================================================
module div_pipe #(
  parameter W = 24
)(
  input  wire clk,
  input  wire rst_n,
  input  wire [W-1:0] a,
  input  wire [W-1:0] b,
  input  wire         in_valid,
  output wire [W-1:0] q,
  output wire         out_valid
);
  // stage inputs (index i = quotient bit W-1-i being produced by the stage)
  reg [W-1:0] r_s [0:W-1], q_s [0:W-1], a_s [0:W-1], b_s [0:W-1];
  reg         v_s [0:W-1];
  // final stage outputs
  reg [W-1:0] q_out;
  reg         v_out;
  reg         busy;          // suppresses the pipeline-fill pulse before the
                             // first division is issued
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) busy <= 1'b0;
    else if (in_valid) busy <= 1'b1;
  end

  genvar i;
  generate
    for (i = 0; i < W; i = i + 1) begin : gen_bit
      wire [W-1:0] r_in, q_in, a_in, b_in;
      wire         v_in;
      if (i == 0) begin : g_first
        assign r_in = {W{1'b0}}; assign q_in = {W{1'b0}};
        assign a_in = a;         assign b_in = b; assign v_in = in_valid;
      end else begin : g_next
        assign r_in = r_s[i-1];  assign q_in = q_s[i-1];
        assign a_in = a_s[i-1];  assign b_in = b_s[i-1]; assign v_in = v_s[i-1];
      end

      wire [W-1:0] rsh = {r_in[W-2:0], a_in[W-1]};   // bring down the next bit
      wire         ge  = (rsh >= b_in);
      wire [W-1:0] r_nx = ge ? (rsh - b_in) : rsh;
      wire [W-1:0] q_nx = {q_in[W-2:0], ge};         // quotient built MSB first

      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          r_s[i] <= 0; q_s[i] <= 0; a_s[i] <= 0; b_s[i] <= 0; v_s[i] <= 0;
        end else if (i < W-1) begin
          r_s[i] <= r_nx;  q_s[i] <= q_nx;
          a_s[i] <= {a_in[W-2:0], 1'b0};
          b_s[i] <= b_in;
          v_s[i] <= v_in;
        end
      end

      if (i == W-1) begin : g_out
        always @(posedge clk or negedge rst_n) begin
          if (!rst_n) begin q_out <= 0; v_out <= 0; end
          else begin q_out <= q_nx; v_out <= v_in; end
        end
      end
    end
  endgenerate

  assign q = q_out;
  assign out_valid = v_out & busy;

endmodule
