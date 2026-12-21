// ============================================================================
//  FlightLLM -- instruction_scheduler.v
// ----------------------------------------------------------------------------
//  "The instruction scheduler decodes the input instructions and schedules
//  different hardware units to perform computations."  (paper Sec. 3.1)
//
//  This module holds the instruction memory, the program counter, and the
//  instruction decoder (isa_decode).  It presents the *current* instruction to
//  the core's datapath controller, and steps the program counter when the
//  controller asserts `advance`.  A SYS instruction terminates the program and
//  pulses `done` (synchronization with the host CPU, Table 1).
//
//  The execution FSM that consumes these instructions lives in the core
//  (flightllm_core.v); together they implement the paper's ISA.
// ============================================================================
`include "defs.vh"

module instruction_scheduler #(
  parameter PROG_DEPTH = 16
)(
  input  wire clk,
  input  wire rst_n,

  input  wire        start,      // host: launch the program
  input  wire        advance,    // datapath controller: step to next instr
  output reg         done,       // program complete (SYS reached)

  // program load port (host / testbench)
  input  wire [63:0] prog_data,
  input  wire        prog_we,
  input  wire [$clog2(PROG_DEPTH)-1:0] prog_addr,

  // decoded current instruction
  output wire [3:0]  op,
  output wire [31:0] addr,
  output wire [7:0]  tid,
  output wire [7:0]  param,
  output reg         instr_valid
);

  reg [63:0] instr_mem [0:PROG_DEPTH-1];
  reg [$clog2(PROG_DEPTH)-1:0] pc;

  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < PROG_DEPTH; i = i + 1) instr_mem[i] <= 64'b0;
    end else if (prog_we) begin
      instr_mem[prog_addr] <= prog_data;
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      pc <= 0; done <= 1'b0; instr_valid <= 1'b0;
    end else if (start) begin
      pc <= 0; done <= 1'b0; instr_valid <= 1'b1;
    end else if (advance) begin
      if (op == `OP_SYS) begin
        done <= 1'b1; instr_valid <= 1'b0;
      end else begin
        pc <= pc + 1;
      end
    end
  end

  wire [63:0] cur = instr_mem[pc];
  isa_decode u_dec (.instr(cur), .op(op), .addr(addr), .tid(tid), .param(param));

endmodule
