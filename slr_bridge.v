// ============================================================================
//  FlightLLM -- slr_bridge.v  (SLR-crossing register slice)
// ----------------------------------------------------------------------------
//  Pipelines a bus across STAGES flip-flop stages.  Used on every core<->memory
//  path that crosses a super logic region (SLR) boundary on a multi-die FPGA:
//  the long inter-SLR wires are broken into register-to-register segments, so
//  the timing cost is a fixed latency of STAGES cycles per crossing.
//  STAGES = 0 degenerates to a wire (core placed in the memory controller SLR).
// ============================================================================
module slr_bridge #(
  parameter W      = 8,
  parameter STAGES = 0
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire [W-1:0] din,
  output wire [W-1:0] dout
);
  generate
    if (STAGES == 0) begin : g_wire
      assign dout = din;
    end else begin : g_pipe
      reg [W-1:0] pipe [0:STAGES-1];
      integer i;
      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          for (i = 0; i < STAGES; i = i + 1) pipe[i] <= {W{1'b0}};
        end else begin
          pipe[0] <= din;
          for (i = 1; i < STAGES; i = i + 1) pipe[i] <= pipe[i-1];
        end
      end
      assign dout = pipe[STAGES-1];
    end
  endgenerate
endmodule
