import random

def spawn_sudoku(rng, row=3, col=3):
    random.seed(rng)
    size = row*col
    
    def is_valid(board, r, c, num):
        for i in range(size):
            if board[r][i] == num:
                return False
            if  board[i][c] == num:
                return False
        start_row, start_col = row*(r//row), col*(c//col)
        for i in range(row):
            for j in range(col):
                if board[start_row + i][start_col + j] == num:
                    return False
        return True
        
    def fill_grid(board):
        for r in range(size):
            for c in range(size):
                if board[r][c] == -1:
                    numbers = list(range(size))
                    random.shuffle(numbers)
                    
                    for num in numbers:
                        if is_valid(board, r, c, num):
                            board[r][c] = num
                            if fill_grid(board):
                                return True
                            board[r][c] = -1
                    return False
        return True
    
    # init
    board = [[-1 for _ in range(size)] for _ in range(size)]
    # spawn board
    fill_grid(board)
    return board

def sudoku_matrix(key, row=2, col=2):
    sudoku = spawn_sudoku(key, row, col)
    r, c = 256//row+1, 256//col+1
    extended = [line * r for _ in range(r) for line in sudoku]
    return [line[:256] for line in extended[:256]]

board = sudoku_matrix(42, 3, 3)
for i in range(240, 255):
    for j in range(240, 255):
        print(f"{board[i][j]}", end=" ");
    print()
    


