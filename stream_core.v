// ============================================================================
//  FlightLLM -- stream_core.v  (streaming matrix-vector datapath)
// ----------------------------------------------------------------------------
//  N datapaths, each fed by its own memory port, consuming one 256-bit weight
//  word (4 rows x 8 INT8 lanes) per cycle.  Load and compute overlap by
//  construction: the address generator keeps N requests in flight at all times
//  (one per port), and a returned word is fed straight into that datapath's
//  four pipelined CSD-chains on the cycle it arrives.  There is no idle
//  load-then-compute phase: the ports stream continuously.
//
//    steady state  : N words/cycle = N*32 bytes/cycle
//    at 225 MHz    : N*7.2 GB/s  (N = 64 saturates the U280's 460 GB/s HBM)
//    datapath cost : 4 pipelined CSD-chains = 32 DSP48E2 per datapath
//
//  The activation vector (8 INT8) stays on-chip for the whole stream
//  (always-on-chip decode).  Each datapath accumulates its own four partial
//  rows; the datapaths' rows are summed at the end so no adder is shared.
//
//  Verified by tb/tb_stream.v for N = 1, 2, 4, 8 (values and throughput).
// ============================================================================
`include "defs.vh"

module stream_core #(
  parameter N     = 4,
  parameter NJ    = 4,
  parameter DIMK  = 8,
  parameter ADDRW = 32
)(
  input  wire clk,
  input  wire rst_n,
  input  wire start,
  input  wire [ADDRW-1:0] w_base,
  input  wire [31:0]      n_words,
  input  wire signed [DIMK*`AW-1:0] act,
  output reg  done,
  output wire signed [NJ*`ACCW-1:0] result,
  output reg  [N-1:0]       rd_en,
  output reg  [N*ADDRW-1:0] rd_addr,
  input  wire [N*256-1:0]   rd_data,
  input  wire [N-1:0]       rd_valid
);
  localparam SELW = $clog2(`MUXW);
  localparam ACCW = `ACCW;

  // ---------------- address generator --------------------------------------
  reg [31:0]  issued;           // words requested so far
  reg [31:0]  received;         // words consumed so far
  reg         busy;

  // ---------------- datapaths ----------------------------------------------
  wire signed [N*NJ*ACCW-1:0] vpu_a, vpu_b;
  wire        [N*NJ-1:0]      vpu_v;
  wire                        consume = |rd_valid;

  genvar u, r;
  generate
    for (u = 0; u < N; u = u + 1) begin : gen_dp
      for (r = 0; r < NJ; r = r + 1) begin : gen_row
        vpu_pipe #(.K(NJ), .SPD(`SPD), .MUXW(`MUXW)) u_vpu (
          .clk         (clk),
          .rst_n       (rst_n),
          .in_valid    (consume),
          .w           (rd_data[u*256 + r*(DIMK*`WW) +: DIMK*`WW]),
          .pool_a      (act),
          .pool_b      ({DIMK*`AW{1'b0}}),
          .sel_a       ({NJ*2*SELW{1'b0}}),
          .sel_b       ({NJ*2*SELW{1'b0}}),
          .mode        (1'b0),
          .group_break ({NJ{1'b0}}),
          .out_valid   (vpu_v[u*NJ + r]),
          .out_a       (vpu_a[(u*NJ + r)*ACCW +: ACCW]),
          .out_b       (vpu_b[(u*NJ + r)*ACCW +: ACCW])
        );
      end
    end
  endgenerate

  // ---------------- accumulation -------------------------------------------
  reg signed [N*NJ*ACCW-1:0] acc;
  integer ai, aj;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) acc <= 0;
    else
      for (ai = 0; ai < N; ai = ai + 1)
        for (aj = 0; aj < NJ; aj = aj + 1)
          if (vpu_v[ai*NJ + aj])
            acc[(ai*NJ + aj)*ACCW +: ACCW] <=
              acc[(ai*NJ + aj)*ACCW +: ACCW] + vpu_a[(ai*NJ + aj)*ACCW +: ACCW];
  end

  genvar r2;
  generate
    for (r2 = 0; r2 < NJ; r2 = r2 + 1) begin : gen_res
      reg signed [ACCW-1:0] s;
      integer uu;
      always @* begin
        s = 0;
        for (uu = 0; uu < N; uu = uu + 1) s = s + acc[(uu*NJ + r2)*ACCW +: ACCW];
      end
      assign result[r2*ACCW +: ACCW] = s;
    end
  endgenerate

  // ---------------- control --------------------------------------------------
  integer i;
  reg [3:0] drain_wait;
  localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_DONE = 2'd3;
  reg [1:0] state;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; done <= 1'b0; busy <= 1'b0;
      rd_en <= 0; rd_addr <= 0; issued <= 0; received <= 0; drain_wait <= 0;
    end else begin
      done <= 1'b0;
      case (state)
        S_IDLE: begin
          if (start) begin
            for (i = 0; i < N; i = i + 1) begin
              rd_en[i] <= 1'b1;
              rd_addr[i*ADDRW +: ADDRW] <= w_base + i;
            end
            issued   <= N;
            received <= 0;
            busy     <= 1'b1;
            state    <= S_RUN;
          end
        end

        S_RUN: begin
          // keep the ports busy with the next N words
          if (issued + N <= n_words) begin
            for (i = 0; i < N; i = i + 1) begin
              rd_en[i] <= 1'b1;
              rd_addr[i*ADDRW +: ADDRW] <= w_base + issued + i;
            end
            issued <= issued + N;
          end else
            rd_en <= 0;

          // consume the words that just arrived
          if (consume) begin
            received <= received + N;
            if (received + N >= n_words) begin
              busy       <= 1'b0;
              drain_wait <= NJ + 3;          // let the CSD-chain pipeline flush
              state      <= S_DRAIN;
            end
          end
        end

        S_DRAIN: begin
          if (drain_wait == 0) state <= S_DONE;
          else drain_wait <= drain_wait - 1;
        end

        S_DONE: begin
          done <= 1'b1; state <= S_IDLE;
        end
      endcase
    end
  end

endmodule
