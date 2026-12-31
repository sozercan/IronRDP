use std::hint::black_box;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ironrdp_egfx::avc444::{self, Avc444Layout, Yuv444Frame};
use ironrdp_graphics::{dwt, quantization, rlgr, subband_reconstruction};
use ironrdp_pdu::codecs::rfx::EntropyAlgorithm::Rlgr3;
use ironrdp_pdu::geometry::ExclusiveRectangle;
use rfx_decode_fixtures::{Driver, LL3_OFFSET, Pattern, fixture, render, stage_fixture};

const RUST: u8 = 0;
const WIDE: u8 = 1;
const BLOOD: u8 = 2;
const RFX: &[u8] = &[RUST, BLOOD];
const AVC: &[u8] = &[RUST, WIDE, BLOOD];

fn select(backend: u8) {
    avc444::BACKEND.store(backend, Ordering::Relaxed);
    dwt::BACKEND.store(backend, Ordering::Relaxed);
}

fn check_rows() {
    // All 256^3 input triples, then widths that cross each SIMD boundary.
    let y: Vec<_> = (0..=u8::MAX).cycle().take(65536).collect();
    let u: Vec<_> = (0..=u8::MAX).flat_map(|x| std::iter::repeat_n(x, 256)).collect();
    let mut v = vec![0; y.len()];
    let mut expected = vec![0; y.len() * 4];
    let mut result = expected.clone();
    for value in 0..=u8::MAX {
        v.fill(value);
        for n in std::iter::once(y.len()).chain(1..=65) {
            let reference = &mut expected[..4 * n];
            select(RUST);
            avc444::convert_row(&y[..n], &u[..n], &v[..n], reference);
            for variant in [WIDE, BLOOD] {
                select(variant);
                let out = &mut result[..4 * n];
                out.fill(0x5a);
                avc444::convert_row(&y[..n], &u[..n], &v[..n], out);
                if let Some(i) = out.iter().zip(reference.iter()).position(|(a, b)| a != b) {
                    panic!(
                        "backend {variant}, width {n}, V={value}, byte {i}: {} != {}",
                        out[i], reference[i]
                    );
                }
            }
        }
    }
}

fn check_dwt() {
    let mut seed = 0x12345678u32;
    let mut scratch = [0; 4096];
    for case in 0..1024 {
        let mut data = [0; 4096];
        for sample in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *sample = match case {
                0 => 0,
                1 => i16::MIN,
                2 => i16::MAX,
                _ => seed as i16,
            };
        }
        let mut reference = data;
        select(RUST);
        dwt::decode(&mut reference, &mut scratch);
        scratch.fill(0x5555);
        select(BLOOD);
        dwt::decode(&mut data, &mut scratch);
        assert!(data == reference, "DWT plane {case} differs");
    }
}

// Rotate the first backend every round. Each sample is a batch mean in ns per operation.
fn measure(name: &str, variants: &[u8], batch: usize, mut run: impl FnMut() -> Duration) {
    let mut samples = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..66 {
        for i in 0..variants.len() {
            let id = variants[(round + i) % variants.len()];
            select(id);
            let elapsed = run();
            if round >= 6 {
                samples[usize::from(id)].push(elapsed.as_secs_f64() * 1e9 / batch as f64);
            }
        }
    }
    for &id in variants {
        let times = &mut samples[usize::from(id)];
        times.sort_by(f64::total_cmp);
        let label = ["rust", "wide", "blood"][usize::from(id)];
        println!("{name},{label},{:.1},{:.1}", (times[29] + times[30]) / 2.0, times[56]);
    }
}

fn remote_fx(pattern: Pattern) {
    let sf = stage_fixture(pattern, Rlgr3);
    let mut plane = [0; 4096];
    rlgr::decode(Rlgr3, &sf.encoded[0], &mut plane).unwrap();
    subband_reconstruction::decode(&mut plane[LL3_OFFSET..]);
    quantization::decode(&mut plane, &sf.quant);
    let mut scratch = [0; 4096];
    let mut tiles = vec![plane; 64];
    let fixture = fixture(pattern, 1920, 1080, Rlgr3);
    let decode = |id| {
        select(id);
        let mut driver = Driver::new(&fixture);
        driver.decode(&fixture.frame);
        driver.image().data().to_vec()
    };
    assert!(decode(RUST) == decode(BLOOD), "{pattern:?} decoded image differs");
    measure(&format!("dwt-{}", pattern.name()), RFX, tiles.len(), || {
        tiles.fill(plane);
        let start = Instant::now();
        for data in &mut tiles {
            dwt::decode(black_box(data), &mut scratch);
        }
        black_box(&tiles);
        start.elapsed()
    });
    select(RUST);
    let mut driver = Driver::new(&fixture);
    measure(&format!("rfx-1080p-{}", pattern.name()), RFX, 1, || {
        let start = Instant::now();
        black_box(driver.decode(&fixture.frame));
        start.elapsed()
    });
}

fn avc(width: u16, height: u16) {
    let rgba = render(Pattern::Photo, width.into(), height.into());
    let full = Yuv444Frame::from_rgba(&rgba, width, height).unwrap();
    let (main, _) = full.split(Avc444Layout::V2).unwrap();
    let mut pixels = Vec::new();
    for codec in ["420", "444"] {
        for (name, region) in [
            (
                "full",
                ExclusiveRectangle {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: height,
                },
            ),
            (
                "crop",
                ExclusiveRectangle {
                    left: 7,
                    top: 3,
                    right: 262,
                    bottom: 130,
                },
            ),
        ] {
            let convert = |out: &mut Vec<u8>| match codec {
                "420" => main.region_to_rgba_into(&region, out),
                _ => full.to_rgba_into(&region, out),
            };
            let mut reference = Vec::new();
            select(RUST);
            convert(&mut reference);
            for id in [WIDE, BLOOD] {
                select(id);
                pixels.clear();
                convert(&mut pixels);
                assert!(pixels == reference, "AVC{codec} backend {id} {name} differs");
            }
            let batch = if name == "crop" { 64 } else { 1 };
            measure(&format!("avc{codec}-{width}-{name}"), AVC, batch, || {
                let start = Instant::now();
                for _ in 0..batch {
                    convert(black_box(&mut pixels));
                    black_box(&pixels);
                }
                start.elapsed()
            });
        }
    }
}

fn row(width: usize) {
    let [y, u, v] = [13, 97, 151].map(|step| (0..width).map(|i| (i * step) as u8).collect::<Vec<_>>());
    let mut out = vec![0; width * 4];
    measure(&format!("row-{width}"), AVC, 512, || {
        let start = Instant::now();
        for _ in 0..512 {
            avc444::convert_row(&y, &u, &v, black_box(&mut out));
            black_box(&out);
        }
        start.elapsed()
    });
}

fn main() {
    check_dwt();
    check_rows();
    eprintln!("DWT and AVC differential checks passed");
    println!("workload,backend,p50_ns,p95_ns");
    for pattern in Pattern::ALL {
        remote_fx(pattern);
    }
    row(255);
    row(3840);
    avc(1920, 1080);
    avc(3840, 2160);
}
