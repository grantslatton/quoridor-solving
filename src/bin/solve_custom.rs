// CLI entry point: solve one width height walls tuple and print a parseable result line.
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    // The reproduction binary expects exactly three positional numeric arguments.
    let width = args[1].parse::<usize>().unwrap();
    let height = args[2].parse::<usize>().unwrap();
    let walls = args[3].parse::<usize>().unwrap();

    let report = solve_quoridor::solve_case(width, height, walls);
    let depth = report
        .proof_depth
        .map(|depth| depth.to_string())
        .unwrap_or_else(|| "none".to_owned());

    // Key=value output keeps the runner parser simple and robust to field order.
    println!(
        "width={} height={} walls={} winner={} method={} depth={} fallback_depth={} nodes={}",
        width,
        height,
        walls,
        report.winner,
        report.method,
        depth,
        report.fallback_depth,
        report.searched_nodes
    );
}
