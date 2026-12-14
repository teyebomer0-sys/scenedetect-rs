//! scenedetect-rs — fast scene-cut detection (zero dependencies; ffmpeg does the decoding).
//!
//! Pipeline: ffprobe (size/fps) -> ffmpeg pipe (downscaled grayscale raw frames)
//!           -> per-frame score (histogram distance + mean abs diff) -> threshold cuts.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

struct Opts {
    input: String,
    threshold: f32,
    min_frames: usize,
    width: u32,
    benchmark: bool,
}

fn parse_args() -> Result<Opts, String> {
    let mut opts = Opts {
        input: String::new(),
        threshold: 0.35,
        min_frames: 15,
        width: 192,
        benchmark: false,
    };
    let mut it = std::env::args().skip(1).peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--benchmark" => opts.benchmark = true,
            "--threshold" => {
                let v = it.next().ok_or("--threshold needs a value")?;
                opts.threshold = v.parse().map_err(|_| format!("bad threshold: {v}"))?;
            }
            "--min-frames" => {
                let v = it.next().ok_or("--min-frames needs a value")?;
                opts.min_frames = v.parse().map_err(|_| format!("bad min-frames: {v}"))?;
            }
            "--width" => {
                let v = it.next().ok_or("--width needs a value")?;
                opts.width = v.parse().map_err(|_| format!("bad width: {v}"))?;
            }
            "-h" | "--help" => {
                println!("Usage: scenedetect-rs <input> [--threshold 0.35] [--min-frames 15] [--width 192] [--benchmark]");
                std::process::exit(0);
            }
            other if other.starts_with("--threshold=") => {
                opts.threshold = other[12..].parse().map_err(|_| "bad --threshold".to_string())?;
            }
            other if other.starts_with("--min-frames=") => {
                opts.min_frames = other[13..].parse().map_err(|_| "bad --min-frames".to_string())?;
            }
            other if other.starts_with("--width=") => {
                opts.width = other[8..].parse().map_err(|_| "bad --width".to_string())?;
            }
            other if other.starts_with('-') => return Err(format!("unknown flag: {other}")),
            other => {
                if opts.input.is_empty() {
                    opts.input = other.to_string();
                } else {
                    return Err(format!("unexpected extra argument: {other}"));
                }
            }
        }
    }
    if opts.input.is_empty() {
        return Err("missing input file".to_string());
    }
    if !Path::new(&opts.input).exists() {
        return Err(format!("input not found: {}", opts.input));
    }
    Ok(opts)
}

/// ffprobe -> (width, height, fps). Falls back to 1280x720@30 when unavailable.
fn probe(path: &str) -> (u32, u32, f64) {
    let fallback = (1280, 720, 30.0);
    let out = Command::new("ffprobe")
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "csv=p=0", path,
        ])
        .output();
    let Ok(out) = out else { return fallback };
    if !out.status.success() {
        return fallback;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = text.trim().split(',').collect();
    if parts.len() < 3 {
        return fallback;
    }
    let w: u32 = parts[0].trim().parse().unwrap_or(fallback.0);
    let h: u32 = parts[1].trim().parse().unwrap_or(fallback.1);
    let fps_str = parts[2].trim();
    let fps = match fps_str.split_once('/') {
        Some((n, d)) => {
            let n: f64 = n.parse().unwrap_or(30.0);
            let d: f64 = d.parse().unwrap_or(1.0);
            if d > 0.0 { n / d } else { 30.0 }
        }
        None => fps_str.parse().unwrap_or(30.0),
    };
    (w, h, if fps > 0.0 && fps < 1000.0 { fps } else { 30.0 })
}

fn fmt_tc(sec: f64) -> String {
    let s = sec.max(0.0);
    let m = (s / 60.0) as u64;
    let rem = s - (m as f64) * 60.0;
    format!("{m:02}:{rem:06.3}")
}

fn main() {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let (src_w, src_h, fps) = probe(&opts.input);
    let dw = opts.width.max(16);
    let dh = (((src_h as u32 * dw) / src_w.max(1)) / 2 * 2).max(2);
    let frame_size = (dw * dh) as usize;

    let mut child = match Command::new("ffmpeg")
        .args([
            "-hide_banner", "-loglevel", "error",
            "-i", &opts.input,
            "-vf", &format!("scale={dw}:{dh}"),
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to start ffmpeg ({e}) — is ffmpeg installed and on PATH?");
            std::process::exit(1);
        }
    };

    let mut reader = std::io::BufReader::with_capacity(1 << 20, child.stdout.take().unwrap());
    let mut prev_gray: Vec<u8> = vec![0u8; frame_size];
    let mut prev_hist = [0f32; 32];
    let mut frame: Vec<u8> = vec![0; frame_size];
    let mut idx: usize = 0;
    let mut last_cut: usize = 0;
    let mut cuts: Vec<(f64, f32)> = Vec::new();
    let started = Instant::now();

    loop {
        match reader.read_exact(&mut frame) {
            Ok(()) => {}
            Err(_) => break, // EOF (or truncated last frame)
        }
        idx += 1;
        if idx == 1 {
            prev_gray.copy_from_slice(&frame);
            let h = histogram(&frame);
            prev_hist = h;
            continue;
        }
        // histogram intersection distance (0 = same, 1 = disjoint)
        let hist = histogram(&frame);
        let mut inter = 0f32;
        let mut mad_sum = 0u64;
        for i in 0..32 {
            inter += prev_hist[i].min(hist[i]);
        }
        for (a, b) in frame.iter().zip(prev_gray.iter()) {
            mad_sum += (*a as i32 - *b as i32).unsigned_abs() as u64;
        }
        let hist_dist = 1.0 - inter;
        let mad = (mad_sum as f32 / frame_size as f32) / 255.0;
        let score = 0.6 * hist_dist + 0.4 * mad;

        if score > opts.threshold && idx - last_cut >= opts.min_frames {
            let t = (idx - 1) as f64 / fps;
            cuts.push((t, score));
            last_cut = idx;
            if !opts.benchmark {
                println!("cut at {} (score {:.3})", fmt_tc(t), score);
            }
        }
        prev_gray.copy_from_slice(&frame);
        prev_hist = hist;
    }
    let _ = child.wait();
    let elapsed = started.elapsed().as_secs_f64();
    let video_len = idx as f64 / fps;

    if !opts.benchmark {
        // scene summary from cuts
        let mut prev = 0.0f64;
        for (i, (t, _)) in cuts.iter().enumerate() {
            println!("scene {}: {} -> {} ({:.1}s)", i + 1, fmt_tc(prev), fmt_tc(*t), t - prev);
            prev = *t;
        }
        println!("scene {}: {} -> {} ({:.1}s)", cuts.len() + 1, fmt_tc(prev), fmt_tc(video_len), video_len - prev);
    }
    println!(
        "frames={} video={:.1}s processed_in={:.2}s realtime_x={:.1}",
        idx,
        video_len,
        elapsed,
        if elapsed > 0.0 { video_len / elapsed } else { 0.0 }
    );
    println!("cuts={}", cuts.len());
}

fn histogram(frame: &[u8]) -> [f32; 32] {
    let mut h = [0f32; 32];
    for &p in frame {
        h[(p >> 3) as usize] += 1.0;
    }
    let n = frame.len() as f32;
    for v in h.iter_mut() {
        *v /= n;
    }
    h
}
