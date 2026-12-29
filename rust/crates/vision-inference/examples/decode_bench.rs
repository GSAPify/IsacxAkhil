//! cargo run --release --example decode_bench
use std::{hint::black_box, time::Instant};
use vision_inference::postprocess::{decode_yolov8, Detection};

fn scalar(data: &[f32], n: usize) -> Vec<Detection> {
    let mut out = Vec::new();
    for i in 0..n {
        let (class_id, score) = (4..84)
            .map(|c| (c - 4, data[c * n + i]))
            .fold((0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
        if score < 0.99 {
            continue;
        }
        let (x, y, w, h) = (data[i], data[n + i], data[2 * n + i], data[3 * n + i]);
        out.push(Detection {
            class_id,
            score,
            bbox: [x - w / 2., y - h / 2., x + w / 2., y + h / 2.],
        });
    }
    out
}
fn median(mut f: impl FnMut() -> Vec<Detection>) -> u128 {
    let mut timings = Vec::new();
    for _ in 0..101 {
        let start = Instant::now();
        black_box(f());
        timings.push(start.elapsed().as_nanos());
    }
    timings.sort_unstable();
    timings[50]
}
fn main() {
    let n = 8400;
    let mut seed = 7_u32;
    let data: Vec<f32> = (0..84 * n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32 / u32::MAX as f32).powi(8)
        })
        .collect();
    let baseline = || scalar(black_box(&data), black_box(n));
    let tiled = || decode_yolov8(black_box(&[1, 84, n]), black_box(&data), 0.99).unwrap();
    assert_eq!(baseline(), tiled());
    let before = median(baseline);
    let after = median(tiled);
    println!(
        "8400 anchors x 80 classes, median of 101, scalar {before} ns, tiled {after} ns, {:.2}x",
        before as f64 / after as f64
    );
}
