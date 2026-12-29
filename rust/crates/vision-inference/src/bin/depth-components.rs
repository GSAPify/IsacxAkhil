//! Connected-component inference on a calibrated height band.
//! stdin: packed little-endian u16 depth in mm. stdout: one JSON array per frame.
use anyhow::{ensure, Result};
use std::io::{self, Read};

fn detect(raw: &[u8], width: usize, near: u16, far: u16) -> Vec<[usize; 5]> {
    let mut mask: Vec<bool> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| (near..=far).contains(&u16::from_le_bytes(*b)))
        .collect();
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..mask.len() {
        if !mask[seed] {
            continue;
        }
        mask[seed] = false;
        stack.push(seed);
        let (mut left, mut top, mut right, mut bottom, mut count) = (width, mask.len(), 0, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % width, i / width);
            left = left.min(x);
            right = right.max(x + 1);
            top = top.min(y);
            bottom = bottom.max(y + 1);
            count += 1;
            for next in [
                i.checked_sub(width),
                Some(i + width),
                x.checked_sub(1).map(|_| i - 1),
                (x + 1 < width).then_some(i + 1),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(pixel) = mask.get_mut(next) {
                    if *pixel {
                        *pixel = false;
                        stack.push(next);
                    }
                }
            }
        }
        if count >= 40 {
            out.push([left, top, right, bottom, count]);
        }
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse())
        .collect::<Result<_, _>>()?;
    ensure!(args.len() == 4, "expected width height near_mm far_mm");
    let (w, h, near, far) = (args[0], args[1], args[2], args[3]);
    ensure!(
        (1..=4096).contains(&w)
            && (1..=4096).contains(&h)
            && near > 0
            && near < far
            && far <= 65535,
        "invalid image dimensions or depth interval"
    );
    let mut input = io::stdin().lock();
    let mut frame = vec![0; 2 * w * h];
    while input.read(&mut frame[..1])? != 0 {
        input.read_exact(&mut frame[1..])?;
        println!(
            "{}",
            serde_json::to_string(&detect(&frame, w, near as u16, far as u16))?
        );
    }
    Ok(())
}

#[test]
fn edges_do_not_wrap_and_speckles_drop() {
    let mut frame = vec![0u16; 24 * 10];
    for row in frame.chunks_mut(24) {
        row[..4].fill(950);
        row[20..].fill(960);
    }
    frame[12] = 951;
    let bytes: Vec<_> = frame.into_iter().flat_map(u16::to_le_bytes).collect();
    assert_eq!(
        detect(&bytes, 24, 950, 960),
        vec![[0, 0, 4, 10, 40], [20, 0, 24, 10, 40]]
    );
}
