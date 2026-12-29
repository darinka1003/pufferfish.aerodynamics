mod flow;
mod geometry;
mod lines;
mod output;
mod pressure;
mod render;
use clap::Parser;
use flow::{Field, Grid};
use ndarray::{arr0, Array0, Array4, ArrayView4};
use ndarray_npy::{NpzReader, NpzWriter, ReadNpyError, ReadNpzError};
use std::{
    fs::File,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    version,
    about = "Compute airflow past an inflated pufferfish and render its streamlines"
)]
struct Args {
    /// Use a 120 x 72 x 72 grid and a 1200 px output
    #[arg(long)]
    quick: bool,
    /// Output folder for the images and movie
    #[arg(long, default_value = ".")]
    out: PathBuf,
    /// Diameter-based Reynolds number (100 to 300)
    #[arg(long, default_value = "260", conflicts_with = "load")]
    re: f64,
    /// Reference speed in m/s for the legend at fixed Re
    #[arg(long, default_value = "20")]
    speed: f32,
    /// Normal sampling offset, in units of the body radius
    #[arg(long, default_value = "0.12")]
    offset: f32,
    /// Export an eight-second H.264 loop with FFmpeg
    #[arg(long)]
    movie: bool,
    /// Save a NumPy-compatible velocity archive
    #[arg(long, value_name = "NPZ")]
    save: Option<PathBuf>,
    /// Render an existing velocity archive without solving again
    #[arg(long, value_name = "NPZ")]
    load: Option<PathBuf>,
    /// Skip rendering for a solver benchmark or a field export
    #[arg(long, conflicts_with = "movie")]
    no_render: bool,
    /// Worker count (default up to eight logical CPUs)
    #[arg(long)]
    threads: Option<usize>,
}

fn save(path: &Path, f: &Field) -> Result<()> {
    let mut archive = NpzWriter::new(BufWriter::new(File::create(path)?));
    let data = f.velocity.concat();
    let g = f.g;
    let array = ArrayView4::from_shape((3, g.nx, g.n, g.n), &data)?;
    archive.add_array("v", &array)?;
    archive.add_array("re", &arr0(f.re))?;
    archive.add_array("travel", &arr0(f.travel))?;
    archive.finish()?;
    Ok(())
}

// NumPy infers int64 for a Python literal such as re=260, whereas
// argparse can produce the same value as float64. Both are valid metadata.
fn scalar<R: std::io::Read + std::io::Seek>(archive: &mut NpzReader<R>, name: &str) -> Result<f64> {
    let value: std::result::Result<Array0<f64>, _> = archive.by_name(name);
    match value {
        Ok(a) => Ok(a[()]),
        Err(ReadNpzError::Npy(ReadNpyError::WrongDescriptor(_))) => {
            let a: Array0<i64> = archive.by_name(name)?;
            Ok(a[()] as f64)
        }
        Err(e) => Err(e.into()),
    }
}

fn load(path: &Path) -> Result<Field> {
    let mut archive = NpzReader::new(BufReader::new(File::open(path)?))?;
    let data: Array4<f32> = archive.by_name("v")?;
    let re = scalar(&mut archive, "re")?;
    let travel = scalar(&mut archive, "travel")?;
    let g = match data.dim() {
        (3, 120, 72, 72) => Grid::new(12),
        (3, 200, 120, 120) => Grid::new(20),
        _ => return Err("unexpected velocity dimensions".into()),
    };
    if !data.iter().all(|v| v.is_finite()) {
        return Err("invalid field".into());
    }
    let velocity = std::array::from_fn(|axis| {
        data.index_axis(ndarray::Axis(0), axis)
            .iter()
            .copied()
            .collect()
    });
    Ok(Field {
        g,
        velocity,
        re,
        travel,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let threads = args
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8)));
    if !(1..=256).contains(&threads)
        || !(100.0..=300.).contains(&args.re)
        || !(0.01..=0.50).contains(&args.offset)
        || !(args.speed > 0. && args.speed <= 100.)
    {
        return Err(
            "expected 1..256 threads, Re 100..300, offset 0.01..0.5 and 0 < speed <= 100".into(),
        );
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let parts = geometry::fish();
    let field = match &args.load {
        Some(path) => load(path)?,
        None => flow::solve(&parts, Grid::new(if args.quick { 12 } else { 20 }), args.re),
    };
    if let Some(path) = &args.save {
        save(path, &field)?;
    }
    if !args.no_render {
        let picture = render::render(&parts, &field, args.offset, args.quick);
        let paths = lines::Lines::new(&picture, &field);
        output::export(picture, &paths, &args)?;
    }
    eprintln!("Total {:.3?}", start.elapsed());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::vec3;

    #[test]
    fn python_integer_reynolds_number() {
        let mut writer = NpzWriter::new_compressed(std::io::Cursor::new(Vec::new()));
        writer.add_array("re", &arr0(260_i64)).unwrap();
        writer.add_array("travel", &arr0(9_f64)).unwrap();
        let mut reader = NpzReader::new(writer.finish().unwrap()).unwrap();
        assert_eq!(scalar(&mut reader, "re").unwrap(), 260.);
        assert_eq!(scalar(&mut reader, "travel").unwrap(), 9.);
    }

    #[test]
    fn archive_round_trip() {
        let g = Grid::new(12);
        let mut velocity = std::array::from_fn(|_| vec![0.; g.size()]);
        velocity[1][0] = 0.125;
        velocity[2][g.size() - 1] = -0.375;
        let f = Field {
            g,
            velocity,
            re: 210.,
            travel: 9.,
        };
        let path = std::env::temp_dir().join(format!("puffer-field-{}.npz", std::process::id()));
        save(&path, &f).unwrap();
        let read = load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(f.velocity, read.velocity);
        assert_eq!(read.re, f.re);
        assert_eq!(read.travel, f.travel);
        assert_eq!(read.sample(vec3(-4., -3., -3.)).y, 0.125);
    }

    #[test]
    fn cli_rejects_conflicting_modes() {
        assert!(Args::try_parse_from(["puffer", "--load", "test.npz", "--re", "120"]).is_err());
        assert!(Args::try_parse_from(["puffer", "--movie", "--no-render"]).is_err());
        assert!(Args::try_parse_from(["puffer", "--load", "test.npz", "--quick"]).is_ok());
    }
}
