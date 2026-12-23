module wysh_top (
    input        clk,          // 27 MHz
    output       i2s_bck,
    output       i2s_ws,
    input  [3:0] i2s_sd,
    output       uart_tx
);
    // ---------- BCLK generation: 27MHz/26 = 1.0385 MHz ----------
    reg [4:0] div = 0;
    always @(posedge clk) div <= (div == 5'd25) ? 5'd0 : div + 1'b1;

    wire bclk_rise = (div == 5'd12);
    wire bclk_fall = (div == 5'd25);

    reg bck = 0;
    always @(posedge clk) begin
        if (bclk_rise)      bck <= 1'b1;
        else if (bclk_fall) bck <= 1'b0;
    end
    assign i2s_bck = bck;

    // ---------- Bit counter / WS (standard I2S, 32-bit slots) ----------
    reg [5:0] c = 0;
    reg ws = 0;
    wire [5:0] cn = c + 6'd1;
    reg frame_start = 0;

    always @(posedge clk) begin
        frame_start <= 1'b0;
        if (bclk_fall) begin
            c  <= cn;
            ws <= cn[5];                    // low = left, high = right
            if (cn == 6'd0) frame_start <= 1'b1;
        end
    end
    assign i2s_ws = ws;

    // ---------- Sample capture (MSB arrives 1 BCLK after WS edge) ----------
    reg [15:0] sr [0:3];
    reg [15:0] ch [0:7];
    integer i;
    wire in_left  = (c >= 6'd1  && c <= 6'd16);
    wire in_right = (c >= 6'd33 && c <= 6'd48);

    always @(posedge clk) begin
        if (bclk_rise && (in_left || in_right)) begin
            for (i = 0; i < 4; i = i + 1) begin
                sr[i] <= {sr[i][14:0], i2s_sd[i]};
                if (c == 6'd16) ch[2*i]   <= {sr[i][14:0], i2s_sd[i]};
                if (c == 6'd48) ch[2*i+1] <= {sr[i][14:0], i2s_sd[i]};
            end
        end
    end

    // ---------- Frame packer -> UART ----------
    reg [15:0] tx_buf [0:7];
    reg [4:0]  idx = 0;
    reg        active = 0;
    reg        tx_start = 0;
    reg  [7:0] tx_data = 0;
    wire       tx_busy;

    wire [4:0]  j    = idx - 5'd1;
    wire [15:0] word = tx_buf[j[3:1]];
    wire [7:0]  nextbyte = (idx == 0) ? 8'hA5 : (j[0] ? word[7:0] : word[15:8]);

    always @(posedge clk) begin
        tx_start <= 1'b0;
        if (frame_start) begin
            for (i = 0; i < 8; i = i + 1) tx_buf[i] <= ch[i];
            active <= 1'b1;
            idx    <= 5'd0;
        end else if (active && !tx_busy && !tx_start) begin
            tx_data  <= nextbyte;
            tx_start <= 1'b1;
            idx      <= idx + 1'b1;
            if (idx == 5'd16) active <= 1'b0;
        end
    end

    uart_tx #(.CLKS_PER_BIT(9)) u_tx (
        .clk(clk), .start(tx_start), .data(tx_data),
        .tx(uart_tx), .busy(tx_busy)
    );
endmodule

module uart_tx #(parameter CLKS_PER_BIT = 9) (
    input clk, input start, input [7:0] data,
    output reg tx = 1'b1, output reg busy = 1'b0
);
    reg [9:0] shreg = 10'h3FF;
    reg [3:0] bitn = 0;
    reg [7:0] cnt = 0;

    always @(posedge clk) begin
        if (!busy) begin
            if (start) begin
                shreg <= {1'b1, data, 1'b0};
                busy  <= 1'b1;
                cnt   <= 0;
                bitn  <= 0;
                tx    <= 1'b0;                 // start bit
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
