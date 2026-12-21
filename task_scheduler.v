// ============================================================================
//  FlightLLM -- task_scheduler.v
// ----------------------------------------------------------------------------
//  "The task scheduler assigns tasks to different cores and controls data
//  synchronization."  (paper Sec. 3.1)
//
//  A minimal implementation: on a host `start` pulse it launches every
//  computing core (model-parallel execution), then reports `host_done` once
//  all cores have finished (their SYS synchronization).
// ============================================================================
`include "defs.vh"

module task_scheduler #(
  parameter CORE_NUM = `CORE_NUM
)(
  input  wire clk,
  input  wire rst_n,
  input  wire        host_start,
  input  wire [CORE_NUM-1:0] core_done,
  output reg  [CORE_NUM-1:0] core_start,
  output reg         host_done
);

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      core_start <= 0; host_done <= 1'b0;
    end else begin
      // one-cycle launch pulse to every core
      core_start <= host_start ? {CORE_NUM{1'b1}} : {CORE_NUM{1'b0}};
      if (host_start)
        host_done <= 1'b0;
      else if (&core_done)
        host_done <= 1'b1;
    end
  end

endmodule
