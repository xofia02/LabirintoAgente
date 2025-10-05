import sys
import cv2  # usado apenas para desenhar e salvar vídeo do labirinto
import numpy as np  # usado apenas para criar imagens como matrizes de pixels
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Dict, Set, Tuple

@dataclass(frozen=True)
class Pos:
    x: int
    y: int

    def neighbors(self):
        return [
            Pos(self.x, self.y - 1),
            Pos(self.x + 1, self.y),
            Pos(self.x, self.y + 1),
            Pos(self.x - 1, self.y)
        ]

class Environment:
    def __init__(self, grid: List[List[str]]):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if self.rows > 0 else 0

    @classmethod
    def from_txt(cls, path: str) -> "Environment":
        with open(path, "r", encoding="utf-8") as f:
            lines = [list(l.strip("\n")) for l in f.readlines() if l.strip()]
        return cls(lines)

    def get_at(self, p: Pos) -> str:
        if 0 <= p.y < self.rows and 0 <= p.x < self.cols:
            return self.grid[p.y][p.x]
        return "X"

    def can_move(self, p: Pos) -> bool:
        return self.get_at(p) != "X"

    def apply_move(self, p: Pos) -> int:
        if self.get_at(p) == "o":
            self.grid[p.y][p.x] = "_"
            return 10
        return 0

    def find_char(self, ch: str) -> Optional[Pos]:
        for y in range(self.rows):
            for x in range(self.cols):
                if self.grid[y][x] == ch:
                    return Pos(x, y)
        return None

    def all_chars(self, ch: str) -> List[Pos]:
        return [Pos(x, y) for y in range(self.rows) for x in range(self.cols) if self.grid[y][x] == ch]

    def copy_grid(self):
        return [row.copy() for row in self.grid]

class Agent:
    def __init__(self, env: Environment, start: Pos):
        self.env = env
        self.pos = start
        self.score = 0
        self.steps = 0
        self.food_collected = 0
        self.path_history: List[Pos] = [start]
        self.frame_callback = None

    def set_frame_callback(self, cb):
        self.frame_callback = cb

    def move_to(self, pos: Pos):
        if not self.env.can_move(pos):
            return False
        reward = self.env.apply_move(pos)
        self.pos = pos
        self.steps += 1
        self.score += reward - 1
        if reward > 0:
            self.food_collected += 1
        self.path_history.append(pos)
        if self.frame_callback:
            self.frame_callback(self.env.copy_grid(), self.pos)
        return True

    def shortest_path_to(self, goal: Pos) -> Optional[List[Pos]]:
        q = deque([self.pos])
        prev: Dict[Tuple[int,int], Optional[Tuple[int,int]]] = {}
        prev[(self.pos.x, self.pos.y)] = None
        found = False
        while q:
            cur = q.popleft()
            if cur.x == goal.x and cur.y == goal.y:
                found = True
                break
            for nxt in cur.neighbors():
                if self.env.can_move(nxt) and (nxt.x, nxt.y) not in prev:
                    prev[(nxt.x, nxt.y)] = (cur.x, cur.y)
                    q.append(nxt)
        if not found:
            return None
        path = []
        cur = (goal.x, goal.y)
        while cur is not None:
            path.append(Pos(*cur))
            cur = prev[cur]
        path.reverse()
        return path

    def follow_path(self, path: List[Pos]):
        for p in path[1:]:
            self.move_to(p)

    def explore_all(self):
        visited: Set[Tuple[int,int]] = set()
        def dfs(cur: Pos):
            visited.add((cur.x, cur.y))
            for nxt in cur.neighbors():
                if (nxt.x, nxt.y) not in visited and self.env.can_move(nxt):
                    if self.move_to(nxt):
                        dfs(nxt)
                        self.move_to(cur)
        dfs(self.pos)

    def eat_all_nearest(self, exit_pos: Pos):
        while True:
            foods = self.env.all_chars("o")
            if not foods:
                break
            best_path = None
            for food in foods:
                path = self.shortest_path_to(food)
                if path and (best_path is None or len(path) < len(best_path)):
                    best_path = path
            if best_path:
                self.follow_path(best_path)
            else:
                break
        path_exit = self.shortest_path_to(exit_pos)
        if path_exit:
            self.follow_path(path_exit)

class Renderer:
    def __init__(self, cell_size=24):
        self.cell_size = cell_size

    def render_frame(self, grid, agent_pos: Pos):
        rows, cols = len(grid), len(grid[0])
        h, w = rows * self.cell_size, cols * self.cell_size
        img = np.ones((h, w, 3), dtype=np.uint8) * 255
        cmap = {"X": (0,0,0), "_": (255,255,255), "o": (0,255,0),
                "E": (255,0,0), "S": (0,0,255)}
        for y in range(rows):
            for x in range(cols):
                color = cmap.get(grid[y][x], (200,200,200))
                cv2.rectangle(img,
                              (x*self.cell_size, y*self.cell_size),
                              ((x+1)*self.cell_size, (y+1)*self.cell_size),
                              color, -1)
        cx = agent_pos.x*self.cell_size + self.cell_size//2
        cy = agent_pos.y*self.cell_size + self.cell_size//2
        cv2.circle(img, (cx,cy), self.cell_size//3, (0,165,255), -1)
        return img

    def create_writer(self, filename, fps, grid):
        h, w = len(grid)*self.cell_size, len(grid[0])*self.cell_size
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(filename, fourcc, fps, (w,h))
        return writer

def main():
    if len(sys.argv) < 2:
        print("Uso: python agent_labyrinth.py labirinto.txt")
        return

    env1 = Environment.from_txt(sys.argv[1])
    env2 = Environment.from_txt(sys.argv[1])
    entrada = env1.find_char("E")
    saida = env1.find_char("S")
    if not entrada or not saida:
        print("Labirinto precisa de E (entrada) e S (saída).")
        return

    agent1 = Agent(env1, entrada)
    renderer1 = Renderer(24)
    writer1 = renderer1.create_writer("exploracao.avi", 6, env1.grid)
    agent1.set_frame_callback(lambda g,p: writer1.write(renderer1.render_frame(g,p)))
    writer1.write(renderer1.render_frame(env1.copy_grid(), agent1.pos))
    agent1.explore_all()
    path_exit = agent1.shortest_path_to(saida)
    if path_exit:
        agent1.follow_path(path_exit)
    frame_end = renderer1.render_frame(env1.copy_grid(), agent1.pos)
    for _ in range(8): writer1.write(frame_end)
    writer1.release()
    print(f"[Exploração completa] passos={agent1.steps}, comidas={agent1.food_collected}, score={agent1.score}")

    agent2 = Agent(env2, entrada)
    renderer2 = Renderer(24)
    writer2 = renderer2.create_writer("eficiente.avi", 6, env2.grid)
    agent2.set_frame_callback(lambda g,p: writer2.write(renderer2.render_frame(g,p)))
    writer2.write(renderer2.render_frame(env2.copy_grid(), agent2.pos))
    agent2.eat_all_nearest(saida)
    frame_end2 = renderer2.render_frame(env2.copy_grid(), agent2.pos)
    for _ in range(8): writer2.write(frame_end2)
    writer2.release()
    print(f"[Caminho eficiente] passos={agent2.steps}, comidas={agent2.food_collected}, score={agent2.score}")

if __name__ == "__main__":
    main()
