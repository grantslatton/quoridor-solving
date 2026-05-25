//! Cross-check the optimized solver against an intentionally boring reference implementation.
//!
//! The production solver uses dense wall-configuration indexes, bit masks, precomputed
//! reachability, symmetry, and a transposition table. Those optimizations are exactly the kind of
//! code that can hide indexing bugs. These tests therefore rebuild enough Quoridor from scratch in
//! the most direct way possible: players are `HashMap` keys, walls are a `Vec<Wall>`, wall legality
//! is checked by a fresh BFS, and game solving is ordinary iterative-deepening alpha-beta negamax.
//! The reference implementation is too slow for real results, but it is small and independent
//! enough to catch obvious disagreements on tiny boards.

use std::collections::{HashMap, VecDeque};

// The reference code names players directly so per-player data can live in HashMaps below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Player {
    Player1,
    Player2,
}

impl Player {
    // Turns alternate every move, so the only player operation needed is "the other one".
    fn other(self) -> Player {
        match self {
            Player::Player1 => Player::Player2,
            Player::Player2 => Player::Player1,
        }
    }

    // The optimized solver reports these same names, so tests compare strings at the boundary.
    fn name(self) -> &'static str {
        match self {
            Player::Player1 => "Player1",
            Player::Player2 => "Player2",
        }
    }
}

// The reference solver only asks whether the side to move is losing, unknown, or winning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Score {
    Loss,
    Unknown,
    Win,
}

impl Score {
    // Negamax swaps perspective after every move; win and loss trade places, unknown stays unknown.
    fn negated(self) -> Score {
        match self {
            Score::Loss => Score::Win,
            Score::Unknown => Score::Unknown,
            Score::Win => Score::Loss,
        }
    }
}

// Directions are explicit so movement and BFS can just loop over the four board neighbors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    North,
    South,
    West,
    East,
}

impl Direction {
    // BFS needs all directions; pawn jumping chooses more specific direction triples below.
    const ALL: [Direction; 4] = [
        Direction::North,
        Direction::South,
        Direction::West,
        Direction::East,
    ];
}

// Quoridor walls are horizontal or vertical, both anchored at a wall slot between four cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WallDirection {
    Horizontal,
    Vertical,
}

// The reference engine stores wall coordinates literally instead of packing them into bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wall {
    row: usize,
    col: usize,
    direction: WallDirection,
}

// HashMaps make this state deliberately unoptimized and hard to confuse with production layout.
#[derive(Clone, Debug)]
struct State {
    turn: Player,
    square: HashMap<Player, usize>,
    walls_left: HashMap<Player, u8>,
    walls: Vec<Wall>,
}

// Static board geometry is just dimensions plus the complete list of possible wall placements.
struct ReferenceGame {
    width: usize,
    height: usize,
    wall_slots: Vec<Wall>,
}

// Tests only need the solver's winner and proof depth; method is checked at the call site.
#[derive(Debug)]
struct SolverResult {
    winner: String,
    depth: usize,
}

#[test]
fn reference_negamax_matches_solver_on_small_cases() {
    // Keep these cases small enough that the intentionally slow reference stays under a minute.
    for &(width, height, walls) in &[
        (3, 3, 0),
        (3, 3, 1),
        (3, 3, 2),
        (3, 3, 3),
        (4, 3, 0),
        (4, 3, 1),
        (4, 3, 2),
        (4, 3, 3),
        (4, 4, 0),
        (4, 4, 1),
        (4, 4, 2),
    ] {
        // First ask the optimized implementation for the published answer and proof horizon.
        let solver = run_solver(width, height, walls);
        let proof_depth = solver.depth;

        // Then ask the independent reference implementation to prove the same finite result.
        let game = ReferenceGame::new(width, height);
        let (reference_winner, reference_depth) =
            game.solve_by_iterative_deepening(walls, proof_depth);

        assert_eq!(
            reference_winner.name(),
            solver.winner,
            "{width}x{height} w={walls} at depth {proof_depth}"
        );
        assert_eq!(
            reference_depth, proof_depth,
            "{width}x{height} w={walls} should have the same minimal proof depth"
        );
    }
}

fn run_solver(width: usize, height: usize, walls: usize) -> SolverResult {
    // Use the library API directly; this tests the same solver as the CLI without spawning it.
    let report = solve_quoridor::solve_case(width, height, walls);
    // These tiny cases are finite proof-search wins, not retrograde draw fallback cases.
    assert_eq!(report.method, "proof", "{width}x{height} w={walls}");
    let depth = report
        .proof_depth
        .unwrap_or_else(|| panic!("solver did not report a proof depth"));
    SolverResult {
        winner: report.winner,
        depth,
    }
}

impl ReferenceGame {
    fn new(width: usize, height: usize) -> ReferenceGame {
        let mut wall_slots = Vec::new();
        // Every interior wall slot can hold exactly one horizontal or one vertical wall.
        for row in 0..height - 1 {
            for col in 0..width - 1 {
                wall_slots.push(Wall {
                    row,
                    col,
                    direction: WallDirection::Horizontal,
                });
                wall_slots.push(Wall {
                    row,
                    col,
                    direction: WallDirection::Vertical,
                });
            }
        }

        ReferenceGame {
            width,
            height,
            wall_slots,
        }
    }

    fn solve_by_iterative_deepening(&self, walls: usize, max_depth: usize) -> (Player, usize) {
        // Standard starts: Player1 at the north center, Player2 at the south center.
        let start = State {
            turn: Player::Player1,
            square: HashMap::from([
                (Player::Player1, self.square_index(0, self.width / 2)),
                (
                    Player::Player2,
                    self.square_index(self.height - 1, self.width / 2),
                ),
            ]),
            walls_left: HashMap::from([
                (Player::Player1, walls as u8),
                (Player::Player2, walls as u8),
            ]),
            walls: Vec::new(),
        };

        // Match the optimized solver's proof style: search deeper until a finite win is proven.
        for depth in 1..=max_depth {
            let score = self.negamax(&start, depth, Score::Loss, Score::Win);
            // The root is always Player1 to move, so root win/loss names the actual winner.
            if score == Score::Win {
                return (Player::Player1, depth);
            }
            if score == Score::Loss {
                return (Player::Player2, depth);
            }
        }

        panic!("reference solver found no proof through depth {max_depth}");
    }

    fn negamax(&self, state: &State, depth: usize, mut alpha: Score, beta: Score) -> Score {
        // Terminal states have exact values from the side-to-move perspective.
        if let Some(winner) = self.winner(state) {
            return if winner == state.turn {
                Score::Win
            } else {
                Score::Loss
            };
        }
        // At the search horizon, a nonterminal position is deliberately "not proved".
        if depth == 0 {
            return Score::Unknown;
        }

        let mut best = Score::Loss;
        // Plain alpha-beta negamax: recurse from the child's perspective, then negate back.
        for child in self.successors(state) {
            let score = self
                .negamax(&child, depth - 1, beta.negated(), alpha.negated())
                .negated();
            best = best.max(score);
            alpha = alpha.max(score);
            // If this move is already good enough for the caller, siblings cannot matter.
            if alpha >= beta {
                break;
            }
        }
        best
    }

    fn successors(&self, state: &State) -> Vec<State> {
        let mut successors = Vec::new();
        let player = state.turn;

        // Pawn moves are generated directly from the current wall vector.
        for square in self.legal_pawn_moves(state) {
            let mut next = state.clone();
            next.turn = player.other();
            *next.square.get_mut(&player).unwrap() = square;
            successors.push(next);
        }

        // If the player has no walls, pawn moves are the only legal successors.
        if state.walls_left[&player] == 0 {
            return successors;
        }

        // Try every wall slot by brute force; illegal candidates are filtered below.
        for wall in self.wall_slots.iter().copied() {
            // Quoridor forbids crossing and overlapping walls.
            if state
                .walls
                .iter()
                .copied()
                .any(|placed| walls_conflict(placed, wall))
            {
                continue;
            }

            let mut next_walls = state.walls.clone();
            next_walls.push(wall);
            // Quoridor also forbids wall placements that disconnect either player from goal.
            if !self.can_reach_goal(Player::Player1, state.square[&Player::Player1], &next_walls)
                || !self.can_reach_goal(
                    Player::Player2,
                    state.square[&Player::Player2],
                    &next_walls,
                )
            {
                continue;
            }

            // A legal wall spends one wall and passes the turn.
            let mut next = state.clone();
            next.turn = player.other();
            *next.walls_left.get_mut(&player).unwrap() -= 1;
            next.walls = next_walls;
            successors.push(next);
        }

        successors
    }

    fn legal_pawn_moves(&self, state: &State) -> Vec<usize> {
        let from = state.square[&state.turn];
        let opponent = state.square[&state.turn.other()];
        let mut moves = Vec::new();

        // Each triple is [forward direction, first sidestep, second sidestep] for jump rules.
        for [direction, side_a, side_b] in [
            [Direction::North, Direction::West, Direction::East],
            [Direction::South, Direction::West, Direction::East],
            [Direction::West, Direction::North, Direction::South],
            [Direction::East, Direction::North, Direction::South],
        ] {
            // If the adjacent edge is blocked or off-board, that direction has no move.
            let Some(next) = self.clear_step(from, direction, &state.walls) else {
                continue;
            };

            // If the opponent is not adjacent, this is the ordinary one-square move.
            if next != opponent {
                push_unique(&mut moves, next);
                continue;
            }

            // If the opponent is adjacent and the square behind is clear, jump straight over.
            if let Some(jump) = self.clear_step(opponent, direction, &state.walls) {
                push_unique(&mut moves, jump);
                continue;
            }

            // If the straight jump is blocked, Quoridor allows diagonal sidesteps instead.
            if let Some(side) = self.clear_step(opponent, side_a, &state.walls) {
                push_unique(&mut moves, side);
            }
            if let Some(side) = self.clear_step(opponent, side_b, &state.walls) {
                push_unique(&mut moves, side);
            }
        }

        moves
    }

    fn can_reach_goal(&self, player: Player, start: usize, walls: &[Wall]) -> bool {
        // Wall legality uses the literal rule: after placement, each pawn must have some path.
        let mut seen = vec![false; self.width * self.height];
        let mut queue = VecDeque::new();
        seen[start] = true;
        queue.push_back(start);

        while let Some(square) = queue.pop_front() {
            // Reaching any goal-row square is enough.
            if self.is_goal(player, square) {
                return true;
            }

            // Explore the current graph using clear_step, so walls are handled in one place.
            for direction in Direction::ALL {
                let Some(next) = self.clear_step(square, direction, walls) else {
                    continue;
                };
                if !seen[next] {
                    seen[next] = true;
                    queue.push_back(next);
                }
            }
        }

        false
    }

    fn winner(&self, state: &State) -> Option<Player> {
        // A player wins immediately upon occupying their opposite edge row.
        if self.is_goal(Player::Player1, state.square[&Player::Player1]) {
            Some(Player::Player1)
        } else if self.is_goal(Player::Player2, state.square[&Player::Player2]) {
            Some(Player::Player2)
        } else {
            None
        }
    }

    fn is_goal(&self, player: Player, square: usize) -> bool {
        let row = square / self.width;
        // Player1 races south; Player2 races north.
        match player {
            Player::Player1 => row == self.height - 1,
            Player::Player2 => row == 0,
        }
    }

    fn clear_step(&self, from: usize, direction: Direction, walls: &[Wall]) -> Option<usize> {
        // First reject off-board moves, then scan walls to see whether this edge is blocked.
        let to = self.step(from, direction)?;
        for wall in walls {
            for (a, b) in self.blocked_steps(*wall) {
                if (a == from && b == to) || (a == to && b == from) {
                    return None;
                }
            }
        }
        Some(to)
    }

    fn step(&self, square: usize, direction: Direction) -> Option<usize> {
        // Coordinates are easier to read than packed-neighbor tables in this reference code.
        let row = square / self.width;
        let col = square % self.width;
        match direction {
            Direction::North if row > 0 => Some(self.square_index(row - 1, col)),
            Direction::South if row + 1 < self.height => Some(self.square_index(row + 1, col)),
            Direction::West if col > 0 => Some(self.square_index(row, col - 1)),
            Direction::East if col + 1 < self.width => Some(self.square_index(row, col + 1)),
            _ => None,
        }
    }

    fn blocked_steps(&self, wall: Wall) -> [(usize, usize); 2] {
        // A Quoridor wall has length two, so it blocks exactly two pawn graph edges.
        let square = self.square_index(wall.row, wall.col);
        match wall.direction {
            WallDirection::Horizontal => [
                (square, square + self.width),
                (square + 1, square + self.width + 1),
            ],
            WallDirection::Vertical => [
                (square, square + 1),
                (square + self.width, square + self.width + 1),
            ],
        }
    }

    fn square_index(&self, row: usize, col: usize) -> usize {
        // Row-major indexing is enough for small reference boards.
        row * self.width + col
    }
}

fn walls_conflict(first: Wall, second: Wall) -> bool {
    // A horizontal and vertical wall at the same anchor cross.
    if first.direction != second.direction {
        return first.row == second.row && first.col == second.col;
    }

    // Same-orientation walls conflict when their length-two spans overlap.
    match first.direction {
        WallDirection::Horizontal => first.row == second.row && first.col.abs_diff(second.col) <= 1,
        WallDirection::Vertical => first.col == second.col && first.row.abs_diff(second.row) <= 1,
    }
}

fn push_unique(values: &mut Vec<usize>, value: usize) {
    // Diagonal jump logic can discover the same square twice on tiny boards; keep moves unique.
    if !values.contains(&value) {
        values.push(value);
    }
}
