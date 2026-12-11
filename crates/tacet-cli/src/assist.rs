//! Commands of the meeting assistant: models, transcription, notes, translation, speech.

use std::io::Write;
use std::sync::atomic::AtomicBool;

use anyhow::{anyhow, Result};
use clap::Subcommand;
use tacet_assist::models::{self, ModelStore, Progress, Stage};

#[derive(Subcommand)]
pub enum ModelsCommand {
    /// Show every model and whether it is installed.
    List {
        /// Print as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Download and verify models. Without names, installs the recommended set.
    Install {
        /// Model ids (see `tacet models list`).
        ids: Vec<String>,
    },
    /// Delete installed models.
    Remove {
        /// Model ids.
        #[arg(required = true)]
        ids: Vec<String>,
    },
    /// Print the folder models are kept in.
    Path,
}

pub fn megabytes(bytes: u64) -> String {
    let mb = bytes as f64 / 1e6;
    if mb >= 100.0 {
        format!("{mb:.0} MB")
    } else {
        format!("{mb:.1} MB")
    }
}

pub fn models(command: ModelsCommand) -> Result<()> {
    let store = ModelStore::standard();
    match command {
        ModelsCommand::Path => println!("{}", store.root().display()),
        ModelsCommand::List { json } => {
            let list = store.list();
            if json {
                println!("{}", serde_json::to_string_pretty(&list)?);
                return Ok(());
            }
            println!("Models are kept in {}\n", store.root().display());
            for m in &list {
                let state = if m.installed {
                    "installed".to_string()
                } else if m.partial_bytes > 0 {
                    format!("{} of {} downloaded", megabytes(m.partial_bytes), megabytes(m.spec.bytes))
                } else if m.spec.recommended {
                    "not installed (recommended)".to_string()
                } else {
                    "not installed".to_string()
                };
                println!("{:<22} {:>8}  {}", m.spec.id, megabytes(m.spec.bytes), state);
                println!("    {} — {}", m.spec.name, m.spec.about);
                println!("    languages: {}; licence: {} ({})", m.spec.languages, m.spec.licence, m.spec.author);
            }
        }
        ModelsCommand::Install { ids } => {
            let specs: Vec<&models::ModelSpec> = if ids.is_empty() {
                models::CATALOGUE.iter().filter(|m| m.recommended).collect()
            } else {
                ids.iter()
                    .map(|id| models::find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\". See `tacet models list`.")))
                    .collect::<Result<_>>()?
            };
            let cancel = AtomicBool::new(false);
            for spec in specs {
                if store.is_installed(spec) {
                    println!("{}: already installed", spec.id);
                    continue;
                }
                let mut last = String::new();
                let mut show = |p: &Progress| {
                    let what = match p.stage {
                        Stage::Downloading => "downloading",
                        Stage::Verifying => "verifying",
                        Stage::Unpacking => "unpacking",
                        Stage::Done => "done",
                    };
                    let percent = if p.total > 0 { p.done * 100 / p.total } else { 100 };
                    let line = format!("{}: {what} {percent:>3}% of {}", p.id, megabytes(p.total));
                    if line != last {
                        print!("\r{line:<70}");
                        let _ = std::io::stdout().flush();
                        last = line;
                    }
                };
                let dir = store.install(spec, &mut show, &cancel);
                println!();
                let dir = dir?;
                println!("{}: installed in {}", spec.id, dir.display());
            }
        }
        ModelsCommand::Remove { ids } => {
            for id in ids {
                store.remove(&id)?;
                println!("{id}: removed");
            }
        }
    }
    Ok(())
}
