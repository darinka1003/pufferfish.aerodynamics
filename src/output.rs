//! PNG export with a small scale, and optional streaming video export.
use crate::{
    lines::Lines,
    render::{color, rgb8, Picture, VMAX},
    Args, Result,
};
use ab_glyph::{point, Font, FontRef, ScaleFont};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    process::{Command, Stdio},
};

fn png(path: &Path, img: &[u8], w: usize, h: usize) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    let mut encoder = png::Encoder::new(&mut writer, w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut stream = encoder.write_header()?;
    stream.write_image_data(img)?;
    stream.finish()?;
    writer.flush()?;
    Ok(())
}

const INK: [u8; 3] = [40, 50, 57];
fn label(pic: &mut Picture, font: &FontRef<'_>, text: &str, x: f32, y: f32, size: f32) {
    let font = font.as_scaled(size);
    let width: f32 = text.chars().map(|c| font.h_advance(font.glyph_id(c))).sum();
    let mut pen = point(x - 0.5 * width, y + 0.5 * (font.ascent() + font.descent()));
    for c in text.chars() {
        let mut g = font.scaled_glyph(c);
        g.position = pen;
        pen.x += font.h_advance(g.id);
        if let Some(glyph) = font.outline_glyph(g) {
            let bounds = glyph.px_bounds();
            glyph.draw(|dx, dy, a| {
                let x = bounds.min.x as usize + dx as usize;
                let y = bounds.min.y as usize + dy as usize;
                if x >= pic.view.w || y >= pic.view.h {
                    return;
                }
                let pos = 3 * (y * pic.view.w + x);
                for (p, c) in pic.rgb[pos..pos + 3].iter_mut().zip(INK) {
                    *p = ((1. - a) * (*p as f32) + a * (c as f32)).round() as u8;
                }
            });
        }
    }
}

fn legend(pic: &mut Picture, speed: f32) -> Result<()> {
    let font = FontRef::try_from_slice(epaint_default_fonts::UBUNTU_LIGHT)?;
    let (w, h) = (pic.view.w, pic.view.h);
    let k = w / 1200;
    let (left, right) = (w * 322 / 1000, w * 678 / 1000);
    let top = h - 40 * k;
    for y in top..top + 15 * k {
        for x in left..right {
            let index = 3 * (y * w + x);
            let t = (x - left) as f32 / (right - left - 1) as f32;
            pic.rgb[index..index + 3].copy_from_slice(&rgb8(color(t)));
        }
    }
    for i in 0..=25 {
        let x = left + (right - left) * i / 25;
        let major = i % 5 == 0;
        for y in (top - if major { 7 * k } else { 3 * k })..top {
            let start = 3 * (y * w + x);
            for a in 0..if major { k } else { 1 } {
                pic.rgb[start + 3 * a..start + 3 * a + 3].copy_from_slice(&INK);
            }
        }
        if major {
            let value = speed * VMAX * i as f32 / 25.;
            let ticks = if value != 0. && value < 0.01 {
                format!("{value:.1e}")
            } else {
                format!("{value:.2}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned()
            };
            label(
                pic,
                &font,
                &ticks,
                x as f32,
                (top - 20 * k) as f32,
                17. * k as f32,
            );
        }
    }
    label(
        pic,
        &font,
        "Velocity Magnitude  [m/s]",
        w as f32 * 0.5,
        (top - 49 * k) as f32,
        19. * k as f32,
    );
    Ok(())
}

fn movie(path: &Path, pic: &Picture, lines: &Lines) -> Result<()> {
    let (w, h) = (pic.view.w, pic.view.h);
    let mut command = Command::new("ffmpeg");
    command.args([
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        "30",
        "-i",
        "-",
        "-an",
    ]);
    if w > 1600 {
        command.args(["-vf", "scale=1600:-2:flags=lanczos"]);
    }
    let mut ffmpeg = command
        .args([
            "-vcodec",
            "libx264",
            "-preset",
            "medium",
            "-threads",
            "4",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start ffmpeg for --movie: {e}"))?;
    let mut frame = pic.rgb.clone();
    let mut pipe = ffmpeg.stdin.take().expect("piped input");
    let sent = (0..240).try_for_each(|i| {
        frame.copy_from_slice(&pic.rgb);
        lines.paint(&mut frame, Some(7. * i as f32 / 240.), true);
        pipe.write_all(&frame)
    });
    drop(pipe);
    if !ffmpeg.wait()?.success() {
        return Err("ffmpeg failed to encode the movie".into());
    }
    sent?;
    Ok(())
}

pub fn export(mut pic: Picture, lines: &Lines, args: &Args) -> Result<()> {
    fs::create_dir_all(&args.out)?;
    let (w, h) = (pic.view.w, pic.view.h);
    let mut frame = pic.rgb.clone();
    lines.paint(&mut frame, None, false);
    png(&args.out.join("puffer_clean.png"), &frame, w, h)?;
    legend(&mut pic, args.speed)?;
    frame.copy_from_slice(&pic.rgb);
    lines.paint(&mut frame, None, true);
    png(&args.out.join("puffer.png"), &frame, w, h)?;
    eprintln!("Saved {w} x {h} PNGs in {}", args.out.display());
    if args.movie {
        movie(&args.out.join("puffer.mp4"), &pic, lines)?;
    }
    Ok(())
}
