/// bedrockformation
/// Rust port of the Minecraft Bedrock Formation Finder.
///
/// With no arguments this opens the GUI. With arguments it runs a single
/// headless search using the same command-line format as the original Java
/// implementation, which keeps the README benchmarks reproducible:
///
/// Usage: bedrockformation <seed> <x:z> <floor|roof> [x,y,z:bedrock ...]
/// Example: bedrockformation 124352345 0:0 floor 0,-63,0:1 1,-62,0:1 0,-63,1:0

mod core;
mod gpu;
mod gui;

use std::sync::{Arc, atomic::AtomicBool};

use iced::{Application, Settings, window};

use crate::core::{
    BedrockType, Block, compute_probability, prob_to_threshold, run_search,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        if let Err(e) = gui::App::run(Settings {
            window: window::Settings {
                size: iced::Size::new(800.0, 650.0),
                min_size: Some(iced::Size::new(620.0, 400.0)),
                ..Default::default()
            },
            ..Default::default()
        }) {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Err(e) = run_cli(&args) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

/// Parse and run a single search from command-line arguments.
///
/// This mirrors the original Java tool's interface:
///   `<seed> <x:z> <floor|roof> [x,y,z:1|0 ...]`
/// where the trailing `1`/`0` is whether that block should be bedrock.
fn run_cli(args: &[String]) -> Result<(), String> {
    const USAGE: &str =
        "usage: bedrockformation <seed> <x:z> <floor|roof> [x,y,z:bedrock ...]";

    if args.len() < 3 {
        return Err(USAGE.into());
    }

    let seed = args[0]
        .parse::<i64>()
        .map_err(|_| format!("invalid seed '{}': expected a 64-bit integer", args[0]))?;

    let (center_x, center_z) = args[1]
        .split_once(':')
        .ok_or_else(|| format!("invalid center '{}': expected X:Z", args[1]))?;
    let start_x = center_x
        .parse::<i32>()
        .map_err(|_| format!("invalid center X '{center_x}'"))?;
    let start_z = center_z
        .parse::<i32>()
        .map_err(|_| format!("invalid center Z '{center_z}'"))?;

    let bt = match args[2].to_ascii_lowercase().as_str() {
        "floor" => BedrockType::Floor,
        "roof"  => BedrockType::Roof,
        other   => return Err(format!("invalid layer '{other}': expected 'floor' or 'roof'")),
    };

    let mut blocks = Vec::with_capacity(args.len().saturating_sub(3));
    for spec in &args[3..] {
        let (coords, expected) = spec
            .split_once(':')
            .ok_or_else(|| format!("invalid block '{spec}': expected x,y,z:bedrock"))?;
        let mut parts = coords.split(',');
        let x = parts.next().and_then(|v| v.parse::<i32>().ok())
            .ok_or_else(|| format!("invalid block X in '{spec}'"))?;
        let y = parts.next().and_then(|v| v.parse::<i32>().ok())
            .ok_or_else(|| format!("invalid block Y in '{spec}'"))?;
        let z = parts.next().and_then(|v| v.parse::<i32>().ok())
            .ok_or_else(|| format!("invalid block Z in '{spec}'"))?;
        if parts.next().is_some() {
            return Err(format!("invalid block '{spec}': too many coordinates"));
        }

        let should_be_bedrock = match expected.to_ascii_lowercase().as_str() {
            "1" | "true"  => true,
            "0" | "false" => false,
            _ => return Err(format!("invalid block value in '{spec}': expected 1 or 0")),
        };

        let probability = compute_probability(y, bt);
        blocks.push(Block {
            x,
            y,
            z,
            should_be_bedrock,
            probability,
            prob_threshold: if probability > 0.0 && probability < 1.0 {
                prob_to_threshold(probability)
            } else {
                0
            },
        });
    }

    let cancel = Arc::new(AtomicBool::new(false));
    match run_search(
        seed,
        start_x,
        start_z,
        bt,
        vec![blocks],
        cancel,
        None,
        None,
        0,
    )? {
        Some((x, z, _)) => {
            println!("Found Bedrock Formation at X:{x} Z:{z}");
            Ok(())
        }
        None => Err("search cancelled".into()),
    }
}
