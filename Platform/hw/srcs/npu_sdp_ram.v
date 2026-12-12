`timescale 1ns / 1ps
//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : npu_sdp_ram.v                                                     //
//----------------------------------------------------------------------------//
// Simple dual-port RAM: one write port, one read port, same clock.           //
//                                                                            //
//   * write : when we = 1, mem[waddr] <= wdata at the clock edge.            //
//   * read  : rdata = mem[raddr] one clock after raddr is presented          //
//             (synchronous read, which is what a block RAM provides).        //
//                                                                            //
// Used for the NPU's operand buffers (A rows, B weight tiles). Vivado maps   //
// it onto RAMB36/RAMB18 primitives; DEPTH and WIDTH decide how many.         //
// There is no reset: memory contents are meaningless until written, and      //
// every word the array reads has been written by the AXI reader first.       //
//                                                                            //
// Tested by: sim/tb_npu.cpp (Verilator) through NPU.v.                        //
//============================================================================//
module npu_sdp_ram #(
    parameter WIDTH = 32,                 // bits per word
    parameter DEPTH = 1024,               // number of words
    parameter AW    = 10                  // address bits, 2**AW >= DEPTH
) (
    input                  clk,
    // write port
    input                  we,            // write enable
    input      [AW-1:0]    waddr,         // word address to write
    input      [WIDTH-1:0] wdata,         // data to write
    // read port
    input      [AW-1:0]    raddr,         // word address to read
    output reg [WIDTH-1:0] rdata          // mem[raddr], valid one cycle later
);
    // The attribute asks Vivado for block RAM explicitly (the default would
    // also choose it for these sizes, but this documents the intent).
    (* ram_style = "block" *) reg [WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;      // write port
        rdata <= mem[raddr];              // read port, registered
    end
endmodule
