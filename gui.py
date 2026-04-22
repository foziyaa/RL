import tkinter as tk

# Colors
BG_COLOR = "#1E1E1E"
GRID_COLOR = "#555555"
TEXT_COLOR = "#E0E0E0"
CELL_BG_COLOR = "#2D2D2D"
SELECTED_COLOR = "#4CAF50"

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 700
BOARD_SIZE = 400
CELL_SIZE = BOARD_SIZE // 4
BOARD_X = (WINDOW_WIDTH - BOARD_SIZE) // 2
BOARD_Y = (WINDOW_HEIGHT - BOARD_SIZE) // 2 - 20

# Number selection panel
NUMBERS = [-3, -2, -1, 1, 2, 3]
PANEL_Y = 580
BTN_WIDTH = 60
BTN_SPACING = 20

class GUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Matrix Game")
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.configure(bg=BG_COLOR)
        
        self.canvas = tk.Canvas(self.root, width=WINDOW_WIDTH, height=WINDOW_HEIGHT, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.canvas.bind("<Button-1>", self.on_click)
        
        self.selected_number = None
        self.human_move_var = tk.StringVar()
        self.human_move = None
        self.last_env = None
        self.last_status = ""
        self.mode_var = tk.StringVar()
        
        self.cancel_var = tk.BooleanVar(value=False)
        self.is_running = True
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.is_running = False
        self.mode_var.set("QUIT")
        self.human_move_var.set("QUIT")
        self.root.destroy()

    def get_game_mode(self):
        if not self.is_running:
            return "QUIT"
            
        self.cancel_var.set(False)
        self.canvas.delete("all")
        
        self.canvas.create_text(WINDOW_WIDTH//2, 100, text="Select Game Mode", fill=TEXT_COLOR, font=("Arial", 36, "bold"))
        
        modes = [
            ("RL Agent (P1) vs Heuristic (P2)", "RL_VS_HEU"),
            ("Human (P1) vs RL Agent (P2)", "HUM_VS_RL"),
            ("Human (P1) vs Heuristic (P2)", "HUM_VS_HEU"),
            ("RL Agent (P1) vs Human (P2)", "RL_VS_HUM")
        ]
        
        for i, (text, mode_id) in enumerate(modes):
            y = 220 + i * 80
            btn = tk.Button(self.root, text=text, font=("Arial", 18), bg=CELL_BG_COLOR, fg=TEXT_COLOR,
                            activebackground=GRID_COLOR, activeforeground=TEXT_COLOR,
                            command=lambda m=mode_id: self.mode_var.set(m))
            self.canvas.create_window(WINDOW_WIDTH//2, y, window=btn)
            
        self.root.wait_variable(self.mode_var)
        
        if not self.is_running:
            return "QUIT"
            
        # Clear buttons
        for widget in self.root.winfo_children():
            if isinstance(widget, tk.Button):
                widget.destroy()
                
        self.canvas.delete("all")
        return self.mode_var.get()
        
    def on_click(self, event):
        if not self.is_running: return
        x, y = event.x, event.y
        
        # Check Menu/Cancel Button (Top Left)
        if 10 <= x <= 120 and 10 <= y <= 50:
            self.cancel_var.set(True)
            self.human_move_var.set("CANCEL")
            return
            
        # Check number panel click
        total_width = len(NUMBERS) * BTN_WIDTH + (len(NUMBERS) - 1) * BTN_SPACING
        start_x = (WINDOW_WIDTH - total_width) // 2
        for i, num in enumerate(NUMBERS):
            btn_x = start_x + i * (BTN_WIDTH + BTN_SPACING)
            if btn_x <= x <= btn_x + BTN_WIDTH and PANEL_Y <= y <= PANEL_Y + BTN_WIDTH:
                self.selected_number = num
                if self.last_env:
                    self.draw_board(self.last_env, self.last_status, True)
                return
                
        # Check board click
        if self.selected_number is not None:
            if BOARD_X <= x <= BOARD_X + BOARD_SIZE and BOARD_Y <= y <= BOARD_Y + BOARD_SIZE:
                c = (x - BOARD_X) // CELL_SIZE
                r = (y - BOARD_Y) // CELL_SIZE
                if 0 <= r < 4 and 0 <= c < 4:
                    self.human_move = (r, c, self.selected_number)
                    self.human_move_var.set("moved")

    def draw_board(self, env, status_text="", show_panel=False):
        if not self.is_running: return
        self.last_env = env
        self.last_status = status_text
        
        self.canvas.delete("all")
        
        # Menu / Cancel Button
        self.canvas.create_rectangle(10, 10, 110, 40, fill="#FF5555", outline="")
        self.canvas.create_text(60, 25, text="< Menu", fill="#FFFFFF", font=("Arial", 14, "bold"))
        
        # Title
        self.canvas.create_text(WINDOW_WIDTH//2, 30, text="Matrix Game", fill=TEXT_COLOR, font=("Arial", 24))
        
        if status_text:
            self.canvas.create_text(WINDOW_WIDTH//2, 70, text=status_text, fill="#FF5555", font=("Arial", 16))
        
        # Board Background
        self.canvas.create_rectangle(BOARD_X - 5, BOARD_Y - 5, BOARD_X + BOARD_SIZE + 5, BOARD_Y + BOARD_SIZE + 5, 
                                fill=GRID_COLOR, outline="")
        
        for r in range(4):
            for c in range(4):
                cx = BOARD_X + c * CELL_SIZE
                cy = BOARD_Y + r * CELL_SIZE
                
                self.canvas.create_rectangle(cx, cy, cx + CELL_SIZE - 2, cy + CELL_SIZE - 2, fill=CELL_BG_COLOR, outline="")
                
                val = env.board[r][c]
                if val is not None:
                    self.canvas.create_text(cx + CELL_SIZE//2, cy + CELL_SIZE//2, text=str(val), 
                                       fill=TEXT_COLOR, font=("Arial", 40, "bold"))
                                       
        if show_panel:
            # Draw number selection panel
            self.canvas.create_text(WINDOW_WIDTH//2, PANEL_Y - 20, text="Select a number and click an empty cell:", fill=TEXT_COLOR, font=("Arial", 14))
            total_width = len(NUMBERS) * BTN_WIDTH + (len(NUMBERS) - 1) * BTN_SPACING
            start_x = (WINDOW_WIDTH - total_width) // 2
            
            for i, num in enumerate(NUMBERS):
                btn_x = start_x + i * (BTN_WIDTH + BTN_SPACING)
                color = SELECTED_COLOR if self.selected_number == num else CELL_BG_COLOR
                self.canvas.create_rectangle(btn_x, PANEL_Y, btn_x + BTN_WIDTH, PANEL_Y + BTN_WIDTH, fill=color, outline=GRID_COLOR)
                self.canvas.create_text(btn_x + BTN_WIDTH//2, PANEL_Y + BTN_WIDTH//2, text=str(num), fill=TEXT_COLOR, font=("Arial", 20))

        self.root.update()

    def get_human_move(self):
        # Wait until a valid move is clicked
        self.root.wait_variable(self.human_move_var)
        if not self.is_running or self.human_move_var.get() == "CANCEL" or self.human_move_var.get() == "QUIT":
            return "QUIT"
        return self.human_move
