    input            clk,
    input            start,
    input      [7:0] data,
    output reg       tx   = 1'b1,
    output reg       busy = 1'b0
);
    reg [9:0] shreg = 10'h3FF;
    reg [3:0] bitn  = 0;
    reg [7:0] cnt   = 0;

    always @(posedge clk) begin
        if (!busy) begin
            if (start) begin
                shreg <= {1'b1, data, 1'b0};
                busy  <= 1'b1;
                cnt   <= 0;
                bitn  <= 0;
                tx    <= 1'b0;
            end
        end else begin
            if (cnt == CLKS_PER_BIT - 1) begin
                cnt <= 0;
                if (bitn == 4'd9) busy <= 1'b0;
                else begin
                    bitn <= bitn + 1'b1;
                    tx   <= shreg[bitn + 1'b1];
                end
            end else cnt <= cnt + 1'b1;
        end
    end
endmodule
