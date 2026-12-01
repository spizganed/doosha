// Measures only the ONNX step in Rust (ort crate, libonnxruntime.so loaded at run time).
// Input: a file with one line per sentence: "ids<TAB>stress" (space separated integers), made by the JS phonemizer.
use ndarray::Array;
use ort::{session::Session, value::Tensor};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let (model, tokens, threads) = (&a[1], &a[2], a[3].parse::<usize>()?);
    let t0 = Instant::now();
    let env = ort::init().build()?;
    let mut s = Session::builder(&env)?.with_intra_threads(threads)?.commit_from_file(model)?;
    let load = t0.elapsed().as_secs_f64();
    let lines: Vec<(Vec<i64>, Vec<i64>)> = std::fs::read_to_string(tokens)?
        .lines()
        .map(|l| {
            let (i, st) = l.split_once('\t').unwrap();
            (i.split(' ').map(|x| x.parse().unwrap()).collect(), st.split(' ').map(|x| x.parse().unwrap()).collect())
        })
        .collect();
    let mut run = |ids: &Vec<i64>, st: &Vec<i64>| -> Result<usize, Box<dyn std::error::Error>> {
        let n = ids.len();
        let out = s.run(ort::inputs![
            "tokens" => Tensor::from_array(Array::from_shape_vec((1, n), ids.clone())?)?,
            "stress" => Tensor::from_array(Array::from_shape_vec((1, n), st.clone())?)?,
            "voice" => Tensor::from_array(Array::from_shape_vec((1,), vec![0i64])?)?,
            "speed" => Tensor::from_array(Array::from_shape_vec((1,), vec![1f32])?)?,
            "pitch_shift" => Tensor::from_array(Array::from_shape_vec((1,), vec![0f32])?)?,
            "pitch_range" => Tensor::from_array(Array::from_shape_vec((1,), vec![1f32])?)?,
        ])?;
        let (_, audio) = out["audio"].try_extract_tensor::<f32>()?;
        Ok(audio.len())
    };
    run(&lines[0].0, &lines[0].1)?;
    let (mut audio, mut first, t1) = (0usize, 0.0, Instant::now());
    for (k, (i, st)) in lines.iter().enumerate() {
        let t = Instant::now();
        audio += run(i, st)?;
        if k == 0 { first = t.elapsed().as_secs_f64(); }
    }
    let synth = t1.elapsed().as_secs_f64();
    let secs = audio as f64 / 24000.0;
    println!("{{\"threads\":{},\"load_s\":{:.2},\"first_s\":{:.3},\"x_realtime\":{:.1},\"audio_s\":{:.1},\"synth_s\":{:.1}}}", threads, load, first, secs / synth, secs, synth);
    Ok(())
}
