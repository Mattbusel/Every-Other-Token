//! Matched OpenAI Chat Completions captures in JSON Lines format.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
};
fn read(path: &str) -> Result<BTreeMap<String, f64>, String> {
    let mut scores = BTreeMap::new();
    for (i, line) in BufReader::new(File::open(path).map_err(|e| e.to_string())?)
        .lines()
        .enumerate()
    {
        let bad = || format!("invalid, duplicate or unscored case on line {}", i + 1);
        let row: serde_json::Value =
            serde_json::from_str(&line.map_err(|_| bad())?).map_err(|_| bad())?;
        let id = row["case"]
            .as_str()
            .filter(|x| !x.is_empty())
            .ok_or_else(bad)?;
        let logs = row
            .pointer("/choices/0/logprobs/content")
            .and_then(|v| v.as_array())
            .filter(|v| !v.is_empty())
            .ok_or_else(bad)?;
        let mut sum = 0.;
        for token in logs {
            let x = token["logprob"]
                .as_f64()
                .filter(|x| *x <= 0. && *x > -9999.)
                .ok_or_else(bad)?;
            sum += x;
        }
        if scores
            .insert(id.into(), (sum / logs.len() as f64).exp())
            .is_some()
        {
            return Err(bad());
        }
    }
    if scores.is_empty() {
        return Err("empty dataset".into());
    }
    Ok(scores)
}
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [b, c, t] = args.as_slice() else {
        return Err("expected baseline.jsonl candidate.jsonl maximum_drop".into());
    };
    let limit = t
        .parse::<f64>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or("invalid limit")?;
    let (b, c) = (read(b)?, read(c)?);
    if b.keys().ne(c.keys()) {
        return Err("unmatched cases".into());
    }
    let mut failed = false;
    for (id, base) in b {
        let score = c[&id];
        let regression = base - score > limit;
        println!(
            "{}",
            serde_json::json!({"case":id,"baseline":base,"candidate":score,"regression":regression})
        );
        failed |= regression;
    }
    if failed {
        std::process::exit(1)
    }
    Ok(())
}
