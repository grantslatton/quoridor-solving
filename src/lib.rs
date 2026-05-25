//! Minimal Quoridor solver used to reproduce the main result table.
//!
//! The solver handles arbitrary small rectangular boards and a per-player wall count. It is
//! designed around the observation that, for the board sizes this repository targets, every
//! non-overlapping wall configuration can be enumerated up front. Once those wall states are
//! dense-indexed, expensive path legality checks become table lookups.
//!
//! Precompute does the board-specific work once:
//! - enumerate all wall masks up to `2 * walls_per_player`;
//! - reject overlapping or crossing wall masks using per-wall conflict bitsets;
//! - for every wall mask, build clear pawn-move direction bits for every square;
//! - flood-fill from each goal row to store which squares can still reach each player's goal;
//! - store shortest goal distances for move ordering;
//! - precompute one-wall transitions and horizontal mirror symmetry.
//!
//! Search then treats a game state as a compact tuple:
//! `(turn, player squares, walls left, wall_configuration_index)`. Pawn moves are generated from
//! clear-direction bitsets. Wall moves iterate the precomputed transition list for the current
//! wall configuration, then perform legality by checking that both pawns' current squares are in
//! the precomputed goal-reachability masks.
//!
//! The solving strategy is proof search by iterative deepening. For a target player, a position is
//! proven when the target has some child that is proven, or the opponent has no child that escapes
//! the proof. A transposition table caches target-specific win and loss depth bounds, and
//! horizontal mirror canonicalization merges symmetric states. Move ordering uses precomputed goal
//! distances plus remaining wall counts.
//!
//! If no finite win is proven by `DRAW_FALLBACK_DEPTH`, the solver enumerates the exact reachable
//! game graph and runs retrograde attractor propagation. Terminal wins seed the queue; a player
//! wins a parent by having one winning child, and loses a parent when every child is already won by
//! the opponent. Any state left unresolved is a draw, which is the standard finite loopy-game
//! treatment needed for forced repetition cases such as the 8x3, three-walls draw.
//!
//! The binary interface is intentionally small: `solve_custom WIDTH HEIGHT WALLS` prints one
//! `key=value` result line consumed by `pareto_frontier.py`.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::hash::{BuildHasherDefault, Hasher};
use std::process::Command;
use std::thread;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
// We index all per-player arrays by this enum, so variant order is part of the layout.
enum Player {
    #[default]
    Player1,
    Player2,
}

impl Player {
    // We frequently switch turns, so keep opponent lookup explicit and cheap.
    fn other(self) -> Player {
        match self {
            Player::Player1 => Player::Player2,
            Player::Player2 => Player::Player1,
        }
    }

    // We store player-specific fields in two-element arrays to avoid duplicate branches.
    fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
// Walls have two orientations; the board position is the upper-left corner of the wall slot.
enum WallDirection {
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy)]
// A Quoridor wall blocks two adjacent pawn edges from this wall-slot coordinate.
struct Wall {
    row: usize,
    col: usize,
    direction: WallDirection,
}

// We first prove finite wins up to this depth, then fall back to retrograde draw solving.
const DRAW_FALLBACK_DEPTH: usize = 256;
// We use a rough entry size to turn memory budgets into table-entry caps.
const TT_ENTRY_BYTES_ESTIMATE: usize = 64;
// We prune the transposition table probabilistically to keep most cached states.
const TT_PRUNE_KEEP_NUMERATOR: u64 = 4;
const TT_PRUNE_KEEP_DENOMINATOR: u64 = 5;
// RSS checks are expensive, so do them only after many new entries.
const TT_RSS_CHECK_INSERTIONS: usize = 5_000_000;
// Memory controls are configured in GiB to make long runs easy to tune.
const GIB: usize = 1024 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
// A solved position is either won by one player or is a cyclic draw.
enum SolveOutcome {
    Win(Player),
    Draw,
}

#[derive(Clone, Copy, PartialEq, Eq)]
// Record which engine classified the position, so retrograde is not reported as a proof.
enum SolveMethod {
    Proof,
    Retrograde,
}

// The CLI reports the outcome, solving method, optional proof depth, and total search effort.
struct SolveReport {
    outcome: SolveOutcome,
    method: SolveMethod,
    proof_depth: Option<usize>,
    searched_nodes: u64,
}

// The engine owns all board-size-specific precompute used by the search.
struct FastEngine {
    width: usize,
    height: usize,
    square_count: usize,
    // For each wall configuration, store which squares can reach each player's goal.
    configurations: Vec<[u128; 2]>,
    // CSR-style adjacency list from a wall configuration to all one-wall extensions.
    wall_transition_offsets: Vec<u32>,
    wall_transitions: Vec<u32>,
    // For each configuration and square, bit flags say which pawn directions are clear.
    clear_directions: Vec<u8>,
    // For move ordering, store shortest distance from every square to each player's goal.
    goal_distances: [Vec<u8>; 2],
    // Horizontal symmetry canonicalization maps squares and wall configurations to mirrors.
    mirror_square: Vec<u8>,
    neighbor_square: Vec<[u8; 4]>,
    mirror_wall_configuration: Vec<u32>,
}

#[derive(Default, Clone, Copy)]
// Search state is compact enough to pack into a u64 transposition key.
struct State {
    turn: Player,
    square: [u8; 2],
    walls_left: [u8; 2],
    walls: u32,
}

impl State {
    // We need player-indexed square lookup in search and evaluation code.
    fn player_square(self, player: Player) -> usize {
        self.square[player.index()] as usize
    }

    // We need player-indexed wall counts for move generation and scoring.
    fn walls_left(self, player: Player) -> u8 {
        self.walls_left[player.index()]
    }
}
// We use a custom hasher because keys are already packed integers.
type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<IdentityHasher>>;

// This bounds the fixed move buffer; small solved boards stay far below it.
const MAX_MOVES: usize = 160;
// pack_state shifts wall indexes by 33 and reserves bit 63 for the target player.
const MAX_PACKED_WALL_CONFIGURATIONS: usize = 1 << 30;

#[derive(Default)]
// HashMap still calls a Hasher, so this hasher just mixes integer keys once.
struct IdentityHasher {
    hash: u64,
}

impl Hasher for IdentityHasher {
    // HashMap asks for the finished hash after feeding the key.
    fn finish(&self) -> u64 {
        self.hash
    }

    // Non-integer keys are rare here, but FNV gives them stable cheap hashing.
    fn write(&mut self, bytes: &[u8]) {
        let mut hash = 0xcbf29ce484222325u64;
        // We fold arbitrary bytes so the hasher remains valid for all HashMap keys.
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        self.hash = mix_hash(hash);
    }

    // Packed u64 state keys can be mixed directly.
    fn write_u64(&mut self, value: u64) {
        self.hash = mix_hash(value);
    }

    // Wall masks may be u128, so fold both halves before mixing.
    fn write_u128(&mut self, value: u128) {
        self.hash = mix_hash(value as u64 ^ ((value >> 64) as u64).rotate_left(32));
    }
}

// We need a cheap avalanche step before using packed keys as hash buckets.
fn mix_hash(mut value: u64) -> u64 {
    value ^= value >> 32;
    value = value.wrapping_mul(0xd6e8_feb8_6659_fd93);
    value ^ (value >> 32)
}

// We cap the transposition table so large cases fail slowly instead of exhausting memory.
fn configured_tt_max_entries() -> usize {
    // Explicit entry caps are useful for reproducing runs on constrained machines.
    if let Some(entries) = env_usize("QUORIDOR_TT_MAX_ENTRIES") {
        return entries.max(1024);
    }

    // Otherwise, take a conservative fraction of physical memory.
    let budget_bytes = env_gib("QUORIDOR_TT_MAX_GIB").unwrap_or_else(|| {
        let physical = physical_memory_bytes().unwrap_or(64 * GIB);
        (physical / 3).clamp(GIB, 48 * GIB)
    });
    (budget_bytes / TT_ENTRY_BYTES_ESTIMATE).max(1024)
}

// We optionally prune by resident set size because HashMap overhead is approximate.
fn configured_max_rss_bytes() -> Option<usize> {
    // Long benchmark runs sometimes prefer entry caps only.
    if env::var("QUORIDOR_MAX_RSS_GIB").ok().as_deref() == Some("off") {
        return None;
    }
    // Explicit RSS budgets override the physical-memory heuristic.
    if let Some(bytes) = env_gib("QUORIDOR_MAX_RSS_GIB") {
        return Some(bytes.max(GIB));
    }

    // Default RSS limit leaves memory for wall precompute and the OS.
    physical_memory_bytes().map(|physical| (physical / 2).clamp(4 * GIB, 64 * GIB))
}

// Environment integers are optional tuning knobs, not required inputs.
fn env_usize(name: &str) -> Option<usize> {
    env::var(name).ok()?.parse().ok()
}

// GiB knobs accept floats so users can set values like 1.5.
fn env_gib(name: &str) -> Option<usize> {
    let value = env::var(name).ok()?.parse::<f64>().ok()?;
    // Non-positive values mean "unset" rather than a tiny invalid budget.
    if value <= 0.0 {
        return None;
    }
    Some((value * GIB as f64) as usize)
}

// We ask macOS for physical memory; failure just falls back to defaults.
fn physical_memory_bytes() -> Option<usize> {
    let output = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    // If sysctl failed, don't make the solver depend on platform details.
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout).trim().parse().ok()
}

// We query current RSS so the table can self-prune during long searches.
fn resident_set_bytes() -> Option<usize> {
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p"])
        .arg(std::process::id().to_string())
        .output()
        .ok()?;
    // RSS pruning is opportunistic; failing to read it should not stop solving.
    if !output.status.success() {
        return None;
    }
    let kib = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse::<usize>()
        .ok()?;
    Some(kib * 1024)
}

// Human-readable memory labels keep progress logs compact.
fn bytes_label(bytes: usize) -> String {
    format!("{:.1}GiB", bytes as f64 / GIB as f64)
}

// We only need to search depths where target can have made the final winning move.
fn target_relevant_depth(turn: Player, target: Player, depth: usize) -> usize {
    // If the parity is already relevant, keep the requested depth.
    if depth == 0 || (turn == target) == (depth % 2 == 1) {
        depth
    } else {
        // Otherwise the previous ply is the deepest relevant proof for this target.
        depth - 1
    }
}

// Each TT entry stores separate lower/upper facts for the same state and target.
struct TtEntry {
    win_depth: usize,
    loss_depth: usize,
}

// SearchContext carries shared mutable search data through recursive proof search.
struct SearchContext {
    table: BoundedTt,
    searched_nodes: u64,
}

// BoundedTt wraps the transposition table with memory-aware pruning.
struct BoundedTt {
    table: FastHashMap<u64, TtEntry>,
    max_entries: usize,
    max_rss_bytes: Option<usize>,
    insertions_since_rss_check: usize,
    prune_salt: u64,
}

impl BoundedTt {
    // We size the table once per board because configuration count predicts early cache demand.
    fn new(configuration_count: usize) -> BoundedTt {
        let max_entries = configured_tt_max_entries();
        // Start large enough to avoid early rehashing but not larger than the cap.
        let initial_capacity = configuration_count
            .saturating_mul(2)
            .min(16_000_000)
            .min(max_entries);
        let max_rss_bytes = configured_max_rss_bytes();
        // Emit the memory policy so reproduced runs record their constraints.
        eprintln!(
            "tt limit entries={} approx_budget={} rss_limit={}",
            max_entries,
            bytes_label(max_entries.saturating_mul(TT_ENTRY_BYTES_ESTIMATE)),
            max_rss_bytes
                .map(bytes_label)
                .unwrap_or_else(|| "off".to_owned())
        );

        BoundedTt {
            table: FastHashMap::with_capacity_and_hasher(
                initial_capacity,
                BuildHasherDefault::default(),
            ),
            max_entries,
            max_rss_bytes,
            insertions_since_rss_check: 0,
            prune_salt: 0x9e37_79b9_7f4a_7c15,
        }
    }

    // Lookup is intentionally a thin wrapper to keep all TT access behind one type.
    fn get(&self, key: &u64) -> Option<&TtEntry> {
        self.table.get(key)
    }

    // We record whether this state is proven or disproven at the requested depth.
    fn record_result(&mut self, key: u64, proven: bool, depth: usize) {
        // Insert default bounds only when the state has not been seen before.
        let (entry, inserted) = match self.table.entry(key) {
            Entry::Occupied(entry) => (entry.into_mut(), false),
            Entry::Vacant(entry) => (
                entry.insert(TtEntry {
                    win_depth: usize::MAX,
                    loss_depth: 0,
                }),
                true,
            ),
        };
        // A proof is reusable at shallower depths, so keep the shallowest proof depth.
        if proven {
            entry.win_depth = entry.win_depth.min(depth);
        } else {
            // A failed proof is reusable at shallower depths, so keep the deepest failure.
            entry.loss_depth = entry.loss_depth.max(depth);
        }

        // Only new entries can push the table over a memory threshold.
        if inserted {
            self.after_insert();
        }
    }

    // We check entry and RSS budgets after insertions.
    fn after_insert(&mut self) {
        // The hard entry cap is cheap to check every time.
        if self.table.len() > self.max_entries {
            self.prune("entry cap");
            return;
        }

        // RSS checks spawn ps, so amortize them across many insertions.
        self.insertions_since_rss_check += 1;
        if self.insertions_since_rss_check < TT_RSS_CHECK_INSERTIONS {
            return;
        }
        self.insertions_since_rss_check = 0;

        // If RSS pruning is disabled, there is nothing else to check.
        let Some(max_rss_bytes) = self.max_rss_bytes else {
            return;
        };
        // If the platform query fails, keep searching under the entry cap.
        let Some(rss_bytes) = resident_set_bytes() else {
            return;
        };
        // Prune when the process has crossed the configured RSS budget.
        if rss_bytes > max_rss_bytes {
            self.prune("rss cap");
        }
    }

    // We drop a stable pseudo-random fraction of entries to free memory without scanning scores.
    fn prune(&mut self, reason: &str) {
        let old_len = self.table.len();
        let old_capacity = self.table.capacity();
        // Change the salt every prune so repeated prunes do not keep the same subset forever.
        self.prune_salt = mix_hash(self.prune_salt.wrapping_add(old_len as u64));
        let salt = self.prune_salt;
        // Retain most entries, selected by key hash rather than by insertion order.
        self.table.retain(|key, _| {
            mix_hash(*key ^ salt) % TT_PRUNE_KEEP_DENOMINATOR < TT_PRUNE_KEEP_NUMERATOR
        });
        // Shrink capacity too; otherwise RSS may not drop after retain.
        self.table.shrink_to(self.table.len());
        // Log pruning so long frontier runs explain slowdowns or repeated memory pressure.
        eprintln!(
            "tt prune reason={} len {}->{} capacity {}->{}",
            reason,
            old_len,
            self.table.len(),
            old_capacity,
            self.table.capacity()
        );
    }
}

#[derive(Clone)]
// MoveList avoids heap allocation in recursive move generation.
struct MoveList {
    moves: [(State, isize); MAX_MOVES],
    len: usize,
}

impl MoveList {
    // We initialize a fixed buffer once per ply.
    fn new() -> MoveList {
        MoveList {
            moves: [(State::default(), 0); MAX_MOVES],
            len: 0,
        }
    }

    // We store moves with a heuristic score so search can visit promising children first.
    fn push_scored(&mut self, state: State, score: isize) {
        self.moves[self.len] = (state, score);
        self.len += 1;
    }

    // Move lists are short enough that insertion sort beats more abstraction and allocation.
    fn sort_by_score(&mut self, descending: bool) {
        // Insert each element into the already-sorted prefix.
        for index in 1..self.len {
            let scored_move = self.moves[index];
            let mut insert = index;

            // Shift worse-scoring entries until this move reaches its sorted position.
            while insert > 0 && (self.moves[insert - 1].1 > scored_move.1) != descending {
                self.moves[insert] = self.moves[insert - 1];
                insert -= 1;
            }

            self.moves[insert] = scored_move;
        }
    }
}

impl FastEngine {
    // Build every wall-state table needed to solve one board size and wall cap.
    fn new_with_max_placed_walls(
        width: usize,
        height: usize,
        max_placed_walls: usize,
    ) -> FastEngine {
        // The bitboard representation stores squares and walls in u128 masks.
        assert!(width >= 2 && height >= 2);
        let square_count = width * height;
        assert!(square_count <= 128);
        let walls = all_wall_positions(width, height);
        assert!(walls.len() <= 128);

        // Precompute static geometry before enumerating dynamic wall configurations.
        let wall_conflicts = wall_conflicts(&walls);
        let mirror_square = mirror_squares(width, height);
        let neighbor_square = neighbor_squares(width, height);
        let mirror_wall = mirror_walls(width, &walls);
        let mut masks = Vec::new();
        // Enumerate every non-conflicting wall mask up to the maximum walls ever placed.
        visit_wall_masks(0, 0, max_placed_walls, &wall_conflicts, &mut masks);

        // For each mask, precompute reachability, distances, and clear pawn directions.
        let (configurations, clear_directions, goal_distances) =
            build_eager_runtime_configurations(width, height, &masks, &neighbor_square, &walls);

        // We need mask -> dense index for transitions and mirrored configurations.
        let configuration_by_mask = masks
            .iter()
            .enumerate()
            .map(|(index, mask)| (*mask, index))
            .collect::<FastHashMap<_, _>>();

        // Precompute all legal one-wall extensions for each wall configuration.
        let (wall_transition_offsets, wall_transitions) = add_wall_transitions(
            &masks,
            &configuration_by_mask,
            &wall_conflicts,
            max_placed_walls,
        );
        // Precompute mirror keys once so canonicalization is a table lookup during search.
        let mirror_wall_configuration =
            mirror_wall_configurations(&masks, &configuration_by_mask, &mirror_wall);

        FastEngine {
            width,
            height,
            square_count,
            configurations,
            wall_transition_offsets,
            wall_transitions,
            clear_directions,
            goal_distances,
            mirror_square,
            neighbor_square,
            mirror_wall_configuration,
        }
    }

    // Solve from the standard start position, checking the expected winner first.
    fn solve(&self, walls_per_player: usize, preferred_target: Player) -> SolveReport {
        let walls_per_player = u8::try_from(walls_per_player).unwrap();
        let start = start_position(self.width, self.height, walls_per_player);
        // Finite win proof search shares one TT across increasing depths.
        let mut context = SearchContext {
            table: BoundedTt::new(self.configurations.len()),
            searched_nodes: 0,
        };

        // If either player has a finite forced win, iterative deepening will find it.
        if let Some(report) =
            self.solve_by_iterative_deepening(start, preferred_target, &mut context)
        {
            return report;
        }

        // If no finite win appears by the cutoff, solve the reachable graph exactly.
        eprintln!("checking retrograde draw fallback after depth={DRAW_FALLBACK_DEPTH}");
        let (outcome, retrograde_nodes) = self.retrograde_outcome(start);
        context.searched_nodes += retrograde_nodes;

        SolveReport {
            outcome,
            method: SolveMethod::Retrograde,
            proof_depth: None,
            searched_nodes: context.searched_nodes,
        }
    }

    // Try to prove a finite win by increasing depth and alternating target players.
    fn solve_by_iterative_deepening(
        &self,
        start: State,
        preferred_target: Player,
        context: &mut SearchContext,
    ) -> Option<SolveReport> {
        let mut last_checked_depth = [0; 2];
        // Increase nominal depth until a win proof is found or draw fallback takes over.
        for depth in 1usize..=DRAW_FALLBACK_DEPTH {
            // Check the expected winner first to reduce work on known result grids.
            for target in [preferred_target, preferred_target.other()] {
                let search_depth = target_relevant_depth(start.turn, target, depth);
                // Skip duplicate parity-equivalent depths for this target.
                if search_depth == 0 || search_depth <= last_checked_depth[target.index()] {
                    continue;
                }
                last_checked_depth[target.index()] = search_depth;

                // Log depth progress so long solves are observable.
                eprintln!("checking target={target:?} depth={search_depth}");
                let mut move_lists = vec![MoveList::new(); search_depth + 1];
                // A proof means the target can force a win within this depth.
                if self.proves_target_win(start, search_depth, target, context, &mut move_lists, 0)
                {
                    return Some(SolveReport {
                        outcome: SolveOutcome::Win(target),
                        method: SolveMethod::Proof,
                        proof_depth: Some(search_depth),
                        searched_nodes: context.searched_nodes,
                    });
                }
            }
        }

        // No finite proof within the cutoff; caller should run draw fallback.
        None
    }

    // Return true exactly when target can force a win within depth.
    fn proves_target_win(
        &self,
        state: State,
        depth: usize,
        target: Player,
        context: &mut SearchContext,
        move_lists: &mut [MoveList],
        ply: usize,
    ) -> bool {
        context.searched_nodes += 1;

        // Terminal states are immediate proofs only for their winner.
        if let Some(winner) = self.winner(state) {
            return winner == target;
        }

        // Trim irrelevant parity so cached bounds compare like with like.
        let depth = target_relevant_depth(state.turn, target, depth);
        // At depth zero, a nonterminal state is not yet a proof.
        if depth == 0 {
            return false;
        }

        // Include target in the high bit because the same state can prove different facts.
        let key = self.canonical_key(state) | ((target.index() as u64) << 63);
        // Reuse prior proof/failure if it applies at this depth.
        if let Some(entry) = context.table.get(&key) {
            // A shallower win proof also proves all deeper searches.
            if entry.win_depth <= depth {
                return true;
            }

            // A deeper failed proof also fails all shallower searches.
            if entry.loss_depth >= depth {
                return false;
            }
        }

        // Generate moves scored from target's perspective, then visit best candidates first.
        self.successors_into_for_target(state, target, &mut move_lists[ply]);
        move_lists[ply].sort_by_score(state.turn == target);
        let move_count = move_lists[ply].len;
        // Target needs one winning child; opponent needs every child to still win for target.
        let decisive_proven = state.turn == target;
        let mut proven = !decisive_proven;

        // Search children until the side to move can decide the proof.
        for move_index in 0..move_count {
            let child = move_lists[ply].moves[move_index].0;
            // If this child has the decisive truth value, no sibling can change the result.
            if self.proves_target_win(child, depth - 1, target, context, move_lists, ply + 1)
                == decisive_proven
            {
                proven = decisive_proven;
                break;
            }
        }

        // Cache the depth-bound fact before unwinding.
        context.table.record_result(key, proven, depth);
        proven
    }

    // Solve the exact reachable graph as a finite loopy game; unresolved states are draws.
    fn retrograde_outcome(&self, start: State) -> (SolveOutcome, u64) {
        let mut states = vec![start];
        let mut state_index =
            FastHashMap::with_capacity_and_hasher(1024, BuildHasherDefault::default());
        state_index.insert(pack_state(start), 0usize);
        let mut child_offsets = Vec::new();
        let mut children = Vec::new();
        let mut move_list = MoveList::new();

        // First pass: BFS over all exact states reachable from the start position.
        let mut next_state = 0;
        while next_state < states.len() {
            let state = states[next_state];
            child_offsets.push(u32::try_from(children.len()).unwrap());

            // Terminal states have no outgoing moves in the game graph.
            if self.winner(state).is_none() {
                self.successors_into_for_target(state, state.turn, &mut move_list);
                // Every generated child is inserted once and recorded as an outgoing edge.
                for move_index in 0..move_list.len {
                    let child = move_list.moves[move_index].0;
                    let child_key = pack_state(child);
                    let child_index = match state_index.entry(child_key) {
                        Entry::Occupied(entry) => *entry.get(),
                        Entry::Vacant(entry) => {
                            let index = states.len();
                            states.push(child);
                            entry.insert(index);
                            index
                        }
                    };
                    children.push(u32::try_from(child_index).unwrap());
                }
            }

            next_state += 1;
        }
        child_offsets.push(u32::try_from(children.len()).unwrap());

        // Second pass: build reverse edges so child outcomes can update their parents.
        let mut parent_counts = vec![0u32; states.len()];
        for &child in &children {
            parent_counts[child as usize] += 1;
        }
        let mut parent_offsets = Vec::with_capacity(states.len() + 1);
        parent_offsets.push(0u32);
        for count in parent_counts {
            parent_offsets.push(parent_offsets.last().copied().unwrap() + count);
        }
        let mut parents = vec![0u32; children.len()];
        let mut next_parent_slot = parent_offsets[..states.len()].to_vec();
        for parent in 0..states.len() {
            let child_start = child_offsets[parent] as usize;
            let child_end = child_offsets[parent + 1] as usize;
            // Add this parent to every child's reverse-edge range.
            for &child in &children[child_start..child_end] {
                let slot = &mut next_parent_slot[child as usize];
                parents[*slot as usize] = u32::try_from(parent).unwrap();
                *slot += 1;
            }
        }

        // Third pass: retrograde propagation from terminal wins.
        let mut outcome = vec![None; states.len()];
        let mut remaining_children = vec![0u32; states.len()];
        let mut queue = VecDeque::new();
        for (index, state) in states.iter().copied().enumerate() {
            remaining_children[index] = child_offsets[index + 1] - child_offsets[index];
            // Terminal nodes seed the attractor queue with their winner.
            if let Some(winner) = self.winner(state) {
                outcome[index] = Some(winner);
                queue.push_back(index);
            }
        }

        while let Some(child) = queue.pop_front() {
            let child_winner = outcome[child].unwrap();
            let parent_start = parent_offsets[child] as usize;
            let parent_end = parent_offsets[child + 1] as usize;
            // A resolved child may either win the parent immediately or consume one escape.
            for &parent in &parents[parent_start..parent_end] {
                let parent = parent as usize;
                if outcome[parent].is_some() {
                    continue;
                }

                let player = states[parent].turn;
                if player == child_winner {
                    // The player to move can choose this winning child.
                    outcome[parent] = Some(player);
                    queue.push_back(parent);
                } else {
                    // This child is losing for the player; if all children lose, parent loses.
                    remaining_children[parent] -= 1;
                    if remaining_children[parent] == 0 {
                        outcome[parent] = Some(player.other());
                        queue.push_back(parent);
                    }
                }
            }
        }

        let resolved = outcome.iter().filter(|outcome| outcome.is_some()).count();
        eprintln!(
            "retrograde graph states={} edges={} resolved={} draws={}",
            states.len(),
            children.len(),
            resolved,
            states.len() - resolved
        );

        let start_outcome = outcome[0]
            .map(SolveOutcome::Win)
            .unwrap_or(SolveOutcome::Draw);
        (start_outcome, states.len() as u64)
    }

    // Generate legal pawn and wall moves, scoring each child for move ordering.
    fn successors_into_for_target(&self, state: State, target: Player, successors: &mut MoveList) {
        // Reuse caller-owned storage for this ply.
        successors.len = 0;

        let current_configuration = state.walls as usize;
        let offset = current_configuration * self.square_count;
        // Slice out this configuration's precomputed clear-direction table.
        let clear_directions = &self.clear_directions[offset..offset + self.square_count];
        let from = state.player_square(state.turn);
        let opponent = state.player_square(state.turn.other());

        // Pawn moves are always legal if their movement edges are clear.
        for square in bits(legal_pawn_move_mask(
            clear_directions,
            &self.neighbor_square,
            from,
            opponent,
        )) {
            let mut next = state;
            next.turn = state.turn.other();
            next.square[state.turn.index()] = square as u8;
            successors.push_scored(next, self.player_score(next, target, current_configuration));
        }

        // If no walls remain, pawn moves are the full successor set.
        if state.walls_left(state.turn) == 0 {
            return;
        }

        // Wall legality only needs to ensure both current pawns can still reach goals.
        let player1_bit = bit(state.player_square(Player::Player1));
        let player2_bit = bit(state.player_square(Player::Player2));
        let transition_start = self.wall_transition_offsets[current_configuration] as usize;
        let transition_end = self.wall_transition_offsets[current_configuration + 1] as usize;
        // Try every non-conflicting one-wall extension of the current wall mask.
        for transition_index in transition_start..transition_end {
            let next_configuration = self.wall_transitions[transition_index] as usize;
            let configuration = &self.configurations[next_configuration];
            // Reject walls that disconnect either pawn from its goal row.
            if configuration[Player::Player1.index()] & player1_bit == 0
                || configuration[Player::Player2.index()] & player2_bit == 0
            {
                continue;
            }

            // Apply the wall and spend one wall from the player who moved.
            let mut next = state;
            next.turn = state.turn.other();
            next.walls = next_configuration as u32;
            next.walls_left[state.turn.index()] -= 1;
            successors.push_scored(next, self.player_score(next, target, next_configuration));
        }
    }

    // Score a child by relative goal distance and wall reserves for move ordering.
    fn player_score(&self, state: State, player: Player, wall_configuration: usize) -> isize {
        let player_square = state.player_square(player);
        let opponent = player.other();
        let opponent_square = state.player_square(opponent);
        let offset = wall_configuration * self.square_count;
        let player_distance = self.goal_distances[player.index()][offset + player_square] as isize;
        let opponent_distance =
            self.goal_distances[opponent.index()][offset + opponent_square] as isize;
        let player_walls = state.walls_left(player) as isize;
        let opponent_walls = state.walls_left(opponent) as isize;

        opponent_distance - player_distance + player_walls - opponent_walls
    }

    // Use horizontal mirror symmetry so symmetric states share transposition entries.
    fn canonical_key(&self, state: State) -> u64 {
        let mut mirrored = state;
        mirrored.square = state
            .square
            .map(|square| self.mirror_square[square as usize]);
        mirrored.walls = self.mirror_wall_configuration[state.walls as usize];

        // Pick the smaller packed key as the canonical representative.
        pack_state(state).min(pack_state(mirrored))
    }

    // A player wins as soon as their pawn reaches the opposite edge row.
    fn winner(&self, state: State) -> Option<Player> {
        // Player1 starts at the north side and races south.
        if state.player_square(Player::Player1) / self.width == self.height - 1 {
            Some(Player::Player1)
        // Player2 starts at the south side and races north.
        } else if state.player_square(Player::Player2) / self.width == 0 {
            Some(Player::Player2)
        } else {
            None
        }
    }
}

// Compute all pawn moves from a square, including jumps and diagonal sidesteps.
fn legal_pawn_move_mask(
    clear_directions: &[u8],
    neighbor_square: &[[u8; 4]],
    from: usize,
    opponent: usize,
) -> u128 {
    let mut moves = 0;
    let clear_from = clear_directions[from];

    // Try each primary direction with its two sidestep directions for blocked jumps.
    for directions in [
        [Direction::North, Direction::West, Direction::East],
        [Direction::South, Direction::West, Direction::East],
        [Direction::West, Direction::North, Direction::South],
        [Direction::East, Direction::North, Direction::South],
    ] {
        // If the first step is walled off, this direction contributes no move.
        if clear_from & directions[0].bit() != 0 {
            add_pawn_moves_in_direction(
                clear_directions,
                neighbor_square,
                from,
                opponent,
                directions,
                &mut moves,
            );
        }
    }

    moves
}

#[inline(always)]
// Add the pawn move(s) in one direction under Quoridor jump rules.
fn add_pawn_moves_in_direction(
    clear_directions: &[u8],
    neighbor_square: &[[u8; 4]],
    from: usize,
    opponent: usize,
    directions: [Direction; 3],
    moves: &mut u128,
) {
    let [direction, side_a, side_b] = directions;
    let next = neighbor_square[from][direction as usize] as usize;
    // If the opponent is not adjacent in this direction, this is a normal one-step move.
    if next != opponent {
        *moves |= bit(next);
        return;
    }

    // If the square behind the opponent is clear, jump straight over them.
    if clear_directions[opponent] & direction.bit() != 0 {
        let jump_square = neighbor_square[opponent][direction as usize] as usize;
        *moves |= bit(jump_square);
        return;
    }

    // If a straight jump is blocked, diagonal sidesteps around the opponent may be legal.
    if clear_directions[opponent] & side_a.bit() != 0 {
        let side_square = neighbor_square[opponent][side_a as usize] as usize;
        *moves |= bit(side_square);
    }
    // Check the other diagonal sidestep independently.
    if clear_directions[opponent] & side_b.bit() != 0 {
        let side_square = neighbor_square[opponent][side_b as usize] as usize;
        *moves |= bit(side_square);
    }
}

#[derive(Clone, Copy)]
// Directions index neighbor arrays and encode clear-move bits.
enum Direction {
    North,
    South,
    West,
    East,
}

impl Direction {
    // Fixed order must match enum discriminants used for indexing.
    const ALL: [Direction; 4] = [
        Direction::North,
        Direction::South,
        Direction::West,
        Direction::East,
    ];

    // A direction bit marks whether movement along that edge is clear.
    const fn bit(self) -> u8 {
        1 << self as u8
    }

    // Wall placement clears an edge in both directions, so we need the reverse direction.
    const fn opposite(self) -> Direction {
        match self {
            Direction::North => Direction::South,
            Direction::South => Direction::North,
            Direction::West => Direction::East,
            Direction::East => Direction::West,
        }
    }
}

// Pack a state into a u64 for transposition lookup.
fn pack_state(state: State) -> u64 {
    (state.square[Player::Player1.index()] as u64)
        | ((state.square[Player::Player2.index()] as u64) << 8)
        | ((state.walls_left[Player::Player1.index()] as u64) << 16)
        | ((state.walls_left[Player::Player2.index()] as u64) << 24)
        | ((state.turn.index() as u64) << 32)
        | ((state.walls as u64) << 33)
}

// Build the standard centered starting position for this board size.
fn start_position(width: usize, height: usize, walls_per_player: u8) -> State {
    State {
        turn: Player::Player1,
        square: [
            square_index(width, 0, width / 2) as u8,
            square_index(width, height - 1, width / 2) as u8,
        ],
        walls_left: [walls_per_player; 2],
        walls: 0,
    }
}

// Precompute each square's horizontally mirrored square.
fn mirror_squares(width: usize, height: usize) -> Vec<u8> {
    // Visit squares in packed order and reflect only the column.
    (0..height)
        .flat_map(|row| (0..width).map(move |col| square_index(width, row, width - 1 - col) as u8))
        .collect()
}

// Precompute board neighbors; off-board neighbors are marked u8::MAX.
fn neighbor_squares(width: usize, height: usize) -> Vec<[u8; 4]> {
    // This helper keeps underflow-safe boundary checks local to table construction.
    let neighbor = |on_board, square| {
        // Return the neighbor only when the direction stays on the board.
        if on_board {
            square as u8
        } else {
            u8::MAX
        }
    };

    // Build [north, south, west, east] neighbors for every square.
    (0..width * height)
        .map(|square| {
            let row = square / width;
            let col = square % width;
            [
                neighbor(row > 0, square.wrapping_sub(width)),
                neighbor(row + 1 < height, square + width),
                neighbor(col > 0, square.wrapping_sub(1)),
                neighbor(col + 1 < width, square + 1),
            ]
        })
        .collect()
}

// Precompute each wall slot's horizontally mirrored wall slot.
fn mirror_walls(width: usize, walls: &[Wall]) -> Vec<usize> {
    walls
        .iter()
        .map(|wall| {
            // Orientation is unchanged by horizontal reflection; only column changes.
            let direction_offset = wall.direction as usize;
            ((wall.row * (width - 1) + (width - 2 - wall.col)) * 2) + direction_offset
        })
        .collect()
}

// Map every wall configuration to the dense index of its horizontal mirror.
fn mirror_wall_configurations(
    masks: &[u128],
    configuration_by_mask: &FastHashMap<u128, usize>,
    mirror_wall: &[usize],
) -> Vec<u32> {
    masks
        .iter()
        .map(|&mask| {
            let mut mirrored_mask = 0;
            // Mirror each wall bit and rebuild the bit mask.
            for wall in bits(mask) {
                mirrored_mask |= bit(mirror_wall[wall]);
            }
            // All mirrored legal masks were already enumerated, so lookup must succeed.
            configuration_by_mask[&mirrored_mask] as u32
        })
        .collect()
}

// Iterate set-bit indices in a u128 mask from low to high.
fn bits(mut mask: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        // Return None only when no bits remain.
        (mask != 0).then(|| {
            let bit = mask.trailing_zeros() as usize;
            // Clear the lowest set bit before yielding it.
            mask &= mask - 1;
            bit
        })
    })
}

// Enumerate all possible wall slots for this board size.
fn all_wall_positions(width: usize, height: usize) -> Vec<Wall> {
    // Wall slots live between cells, so there are (width-1)*(height-1) anchors.
    (0..height - 1)
        .flat_map(|row| {
            (0..width - 1).flat_map(move |col| {
                // Each anchor can hold either one horizontal or one vertical wall.
                [WallDirection::Horizontal, WallDirection::Vertical].map(move |direction| Wall {
                    row,
                    col,
                    direction,
                })
            })
        })
        .collect()
}

// Precompute which wall slots conflict because they overlap or cross.
fn wall_conflicts(walls: &[Wall]) -> Vec<u128> {
    let mut conflicts = vec![0; walls.len()];

    // Check each unordered pair once and store the symmetric conflict bits.
    for first in 0..walls.len() {
        for second in first + 1..walls.len() {
            // Conflicting walls cannot both appear in one configuration mask.
            if walls_conflict(walls[first], walls[second]) {
                conflicts[first] |= bit(second);
                conflicts[second] |= bit(first);
            }
        }
    }

    conflicts
}

// Recursively enumerate every non-conflicting wall mask up to max_placed_walls.
fn visit_wall_masks(
    next_wall: usize,
    mask: u128,
    max_placed_walls: usize,
    wall_conflicts: &[u128],
    masks: &mut Vec<u128>,
) {
    // Once every wall slot has been considered, record this complete choice set.
    if next_wall == wall_conflicts.len() {
        // We need wall indexes to fit below bit 30, so TT target bits stay disjoint.
        assert!(
            masks.len() < MAX_PACKED_WALL_CONFIGURATIONS,
            "too many wall configurations for packed transposition key"
        );
        masks.push(mask);
        return;
    }

    // Branch 1: skip this wall slot.
    visit_wall_masks(next_wall + 1, mask, max_placed_walls, wall_conflicts, masks);

    // Branch 2: include this wall slot only if it fits and we still have capacity.
    if (mask.count_ones() as usize) < max_placed_walls && mask & wall_conflicts[next_wall] == 0 {
        visit_wall_masks(
            next_wall + 1,
            mask | bit(next_wall),
            max_placed_walls,
            wall_conflicts,
            masks,
        );
    }
}

// Build a compact adjacency list from each wall mask to all legal one-wall additions.
fn add_wall_transitions(
    masks: &[u128],
    configuration_by_mask: &FastHashMap<u128, usize>,
    wall_conflicts: &[u128],
    max_placed_walls: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = Vec::with_capacity(masks.len() + 1);
    let mut transitions = Vec::new();

    // For each mask, append its children to transitions and remember the start offset.
    for &mask in masks {
        offsets.push(transitions.len() as u32);
        // Configurations at the wall cap have no wall-placement children.
        if mask.count_ones() as usize >= max_placed_walls {
            continue;
        }

        // Try every wall slot as the new wall.
        for (wall, conflicts) in wall_conflicts.iter().copied().enumerate() {
            let wall_bit = bit(wall);
            // Reject slots already occupied or conflicting with occupied slots.
            if mask & (wall_bit | conflicts) != 0 {
                continue;
            }

            // The resulting mask was enumerated already, so store its dense index.
            transitions.push(configuration_by_mask[&(mask | wall_bit)] as u32);
        }
    }
    // Sentinel offset lets callers slice the final configuration's transition range.
    offsets.push(transitions.len() as u32);

    (offsets, transitions)
}

// Build per-configuration movement and reachability tables used by the search.
fn build_eager_runtime_configurations(
    width: usize,
    height: usize,
    masks: &[u128],
    neighbor_square: &[[u8; 4]],
    walls: &[Wall],
) -> (Vec<[u128; 2]>, Vec<u8>, [Vec<u8>; 2]) {
    let square_count = width * height;
    // configurations[index][player] is a bit mask of squares reaching that player's goal.
    let mut configurations = vec![[0; 2]; masks.len()];
    // clear_directions is flattened as configuration * square_count + square.
    let mut clear_directions = vec![0; masks.len() * square_count];
    // Distances are temporarily named by goal row, then returned in player order.
    let mut north_goal_distances = vec![0; masks.len() * square_count];
    let mut south_goal_distances = vec![0; masks.len() * square_count];
    // Split work by available CPUs; each mask can be processed independently.
    let worker_count = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .min(masks.len().max(1));
    let chunk_size = masks.len().div_ceil(worker_count).max(1);

    // Scoped threads can borrow the output slices without allocating message buffers.
    thread::scope(|scope| {
        // Zip matching chunks of every output table with the corresponding input masks.
        for ((((configuration_chunk, clear_chunk), north_chunk), south_chunk), mask_chunk) in
            configurations
                .chunks_mut(chunk_size)
                .zip(clear_directions.chunks_mut(chunk_size * square_count))
                .zip(north_goal_distances.chunks_mut(chunk_size * square_count))
                .zip(south_goal_distances.chunks_mut(chunk_size * square_count))
                .zip(masks.chunks(chunk_size))
        {
            scope.spawn(move || {
                // Stack arrays avoid per-mask allocation during precompute.
                let mut direction_bits = [0; 128];
                let mut north_distances = [0; 128];
                let mut south_distances = [0; 128];

                // Process each wall mask in this thread's chunk.
                for (index, mask) in mask_chunk.iter().copied().enumerate() {
                    let clear_range = index * square_count..(index + 1) * square_count;
                    // First derive which pawn edges remain open under this wall mask.
                    clear_direction_bits_into(
                        width,
                        neighbor_square,
                        walls,
                        mask,
                        &mut direction_bits[..square_count],
                    );
                    // Flood from Player2's north goal row.
                    let reaches_north_goal = distances_from_goal_into(
                        width,
                        neighbor_square,
                        &direction_bits[..square_count],
                        0,
                        &mut north_distances[..square_count],
                    );
                    // Flood from Player1's south goal row.
                    let reaches_south_goal = distances_from_goal_into(
                        width,
                        neighbor_square,
                        &direction_bits[..square_count],
                        height - 1,
                        &mut south_distances[..square_count],
                    );

                    // Store reachability masks in player order: Player1 south, Player2 north.
                    configuration_chunk[index] = [reaches_south_goal, reaches_north_goal];
                    // Copy stack scratch arrays into flattened runtime tables.
                    clear_chunk[clear_range.clone()]
                        .copy_from_slice(&direction_bits[..square_count]);
                    north_chunk[clear_range.clone()]
                        .copy_from_slice(&north_distances[..square_count]);
                    south_chunk[clear_range].copy_from_slice(&south_distances[..square_count]);
                }
            });
        }
    });

    // Return goal distances in player order to match Player::index.
    (
        configurations,
        clear_directions,
        [south_goal_distances, north_goal_distances],
    )
}

// Flood-fill from one goal row, producing both distances and the reachable-cell mask.
fn distances_from_goal_into(
    width: usize,
    neighbor_square: &[[u8; 4]],
    clear_directions: &[u8],
    start_row: usize,
    distances: &mut [u8],
) -> u128 {
    distances.fill(u8::MAX);
    let mut reachable = 0;
    // The board has at most 128 squares, so a fixed queue is enough.
    let mut queue = [0usize; 128];
    let mut head = 0;
    let mut tail = 0;
    // Seed BFS with every square in the goal row.
    for col in 0..width {
        let square = square_index(width, start_row, col);
        distances[square] = 0;
        reachable |= bit(square);
        queue[tail] = square;
        tail += 1;
    }

    // Standard BFS over the currently-clear pawn graph.
    while head < tail {
        let square = queue[head];
        head += 1;

        // Relax each clear outgoing direction from this square.
        for direction in Direction::ALL {
            // Walled or off-board directions are absent from clear_directions.
            if clear_directions[square] & direction.bit() == 0 {
                continue;
            }

            let neighbor = neighbor_square[square][direction as usize] as usize;
            // Already-seen squares have their shortest distance.
            if distances[neighbor] != u8::MAX {
                continue;
            }

            // First visit sets shortest distance and extends the BFS queue.
            distances[neighbor] = distances[square] + 1;
            reachable |= bit(neighbor);
            queue[tail] = neighbor;
            tail += 1;
        }
    }
    reachable
}

// Build clear-direction bits for one wall mask.
fn clear_direction_bits_into(
    width: usize,
    neighbor_square: &[[u8; 4]],
    walls: &[Wall],
    wall_mask: u128,
    directions: &mut [u8],
) {
    // Start from the empty-board movement graph.
    for (square, clear) in directions.iter_mut().enumerate() {
        let mut bits = 0;
        // Add every on-board neighbor direction.
        for direction in Direction::ALL {
            if neighbor_square[square][direction as usize] != u8::MAX {
                bits |= direction.bit();
            }
        }
        *clear = bits;
    }
    // Then remove pawn edges blocked by each placed wall.
    for wall_index in bits(wall_mask) {
        for (from_index, to_index, direction) in blocked_step_indices(width, walls[wall_index]) {
            // Clear both directed edges for the same undirected pawn step.
            directions[from_index] &= !direction.bit();
            directions[to_index] &= !direction.opposite().bit();
        }
    }
}

// Decide whether two wall slots cannot coexist.
fn walls_conflict(first: Wall, second: Wall) -> bool {
    // A horizontal and vertical wall at the same anchor cross each other.
    if first.direction != second.direction {
        return first.row == second.row && first.col == second.col;
    }

    // Same-orientation walls conflict when they overlap along their length.
    match first.direction {
        WallDirection::Horizontal => first.row == second.row && first.col.abs_diff(second.col) <= 1,
        WallDirection::Vertical => first.col == second.col && first.row.abs_diff(second.row) <= 1,
    }
}

// Return the two pawn graph edges blocked by one Quoridor wall.
fn blocked_step_indices(width: usize, wall: Wall) -> [(usize, usize, Direction); 2] {
    let square = square_index(width, wall.row, wall.col);
    // Horizontal walls block north/south movement across two adjacent columns.
    match wall.direction {
        WallDirection::Horizontal => [
            (square, square + width, Direction::South),
            (square + 1, square + width + 1, Direction::South),
        ],
        // Vertical walls block east/west movement across two adjacent rows.
        WallDirection::Vertical => [
            (square, square + 1, Direction::East),
            (square + width, square + width + 1, Direction::East),
        ],
    }
}

// Convert row/column coordinates to packed square index.
fn square_index(width: usize, row: usize, col: usize) -> usize {
    row * width + col
}

// Produce a u128 mask with one indexed bit set.
fn bit(index: usize) -> u128 {
    1u128 << index
}

// Public API result keeps the CLI and integration tests away from private solver internals.
pub struct CaseReport {
    pub winner: String,
    pub method: String,
    pub proof_depth: Option<usize>,
    pub fallback_depth: usize,
    pub searched_nodes: u64,
}

// Solve one board geometry and wall count using the same path as the CLI.
pub fn solve_case(width: usize, height: usize, walls: usize) -> CaseReport {
    let preferred_winner = if height.is_multiple_of(2) && walls >= 5 {
        Player::Player1
    } else {
        Player::Player2
    };
    let engine = FastEngine::new_with_max_placed_walls(width, height, walls * 2);
    let report = engine.solve(walls, preferred_winner);
    let winner = match report.outcome {
        SolveOutcome::Win(player) => format!("{player:?}"),
        SolveOutcome::Draw => "Draw".to_owned(),
    };
    let method = match report.method {
        SolveMethod::Proof => "proof".to_owned(),
        SolveMethod::Retrograde => "retrograde".to_owned(),
    };

    CaseReport {
        winner,
        method,
        proof_depth: report.proof_depth,
        fallback_depth: DRAW_FALLBACK_DEPTH,
        searched_nodes: report.searched_nodes,
    }
}
