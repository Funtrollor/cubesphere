//! VTK XML (`.vtu`) and ParaView time-series (`.pvd`) writers.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use cubesphere_core::{CubedSphereMesh, FloatScalar};

/// `Float32` or `Float64`, whichever stores `T` without loss.
fn vtk_float<T: FloatScalar>() -> (&'static str, usize) {
    if size_of::<T>() <= 4 {
        ("Float32", 4)
    } else {
        ("Float64", 8)
    }
}

fn write_float<T: FloatScalar>(w: &mut impl Write, v: T) -> io::Result<()> {
    if size_of::<T>() <= 4 {
        w.write_all(&(v.to_f64() as f32).to_le_bytes())
    } else {
        w.write_all(&v.to_f64().to_le_bytes())
    }
}

/// Writes the spectral-element cubed-sphere mesh and scalar point fields to a VTK XML `.vtu` file.
///
/// Subdivides each `(p + 1) x (p + 1)` element in `[elem][j][i]` order into `p x p` `VTK_QUAD`
/// sub-cells. Arrays are stored as raw little-endian appended data, which ParaView and VTK read
/// directly; coordinates and fields keep the precision of `T` bit for bit.
///
/// # Errors
///
/// Returns `io::ErrorKind::InvalidInput` if any slice in `fields` does not match `mesh.total_nodes`
/// or a field name contains XML markup, or an `io::Error` if creating directories, creating `path`,
/// or writing fails.
pub fn write_vtu<T: FloatScalar>(
    path: impl AsRef<Path>,
    mesh: &CubedSphereMesh<T>,
    fields: &[(&str, &[T])],
) -> io::Result<()> {
    for &(name, slice) in fields {
        if slice.len() != mesh.total_nodes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "VTK field '{name}' length {} does not match mesh nodes {}",
                    slice.len(),
                    mesh.total_nodes
                ),
            ));
        }
        if name.contains(['<', '>', '&', '"']) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("VTK field name '{name}' contains XML markup"),
            ));
        }
    }

    let n = mesh.n_nodes_1d;
    let p = mesh.reference.order;
    let n_points = mesh.total_nodes;
    let n_cells = mesh.n_elems * p * p;
    let (float, float_bytes) = vtk_float::<T>();

    // Every appended block is a u64 byte count followed by the data.
    let mut offset = 0;
    let mut data_array = |ty: &str, attributes: &str, bytes: usize| {
        let tag = format!(
            "<DataArray type=\"{ty}\" {attributes} format=\"appended\" offset=\"{offset}\"/>"
        );
        offset += 8 + bytes;
        tag
    };

    let mut header = String::new();
    let _ = writeln!(
        header,
        "<?xml version=\"1.0\"?>\n\
         <VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n\
         <UnstructuredGrid>\n\
         <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{n_cells}\">"
    );
    if let Some((first, _)) = fields.first() {
        let _ = writeln!(header, "<PointData Scalars=\"{first}\">");
        for (name, _) in fields {
            let tag = data_array(float, &format!("Name=\"{name}\""), float_bytes * n_points);
            let _ = writeln!(header, "{tag}");
        }
        let _ = writeln!(header, "</PointData>");
    }
    let points = data_array(
        float,
        "NumberOfComponents=\"3\"",
        3 * float_bytes * n_points,
    );
    let connectivity = data_array("Int64", "Name=\"connectivity\"", 32 * n_cells);
    let offsets = data_array("Int64", "Name=\"offsets\"", 8 * n_cells);
    let types = data_array("UInt8", "Name=\"types\"", n_cells);
    let _ = write!(
        header,
        "<Points>\n{points}\n</Points>\n\
         <Cells>\n{connectivity}\n{offsets}\n{types}\n</Cells>\n\
         </Piece>\n</UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_"
    );

    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::with_capacity(1 << 18, File::create(path)?);
    w.write_all(header.as_bytes())?;

    let block = |w: &mut BufWriter<File>, bytes: usize| w.write_all(&(bytes as u64).to_le_bytes());
    for (_, values) in fields {
        block(&mut w, float_bytes * n_points)?;
        for &v in *values {
            write_float(&mut w, v)?;
        }
    }
    block(&mut w, 3 * float_bytes * n_points)?;
    for idx in 0..n_points {
        for axis in &mesh.xyz {
            write_float(&mut w, axis[idx])?;
        }
    }
    block(&mut w, 32 * n_cells)?;
    for elem in 0..mesh.n_elems {
        for j in 0..p {
            for i in 0..p {
                let corner = mesh.node_idx(elem, i, j);
                for node in [corner, corner + 1, corner + n + 1, corner + n] {
                    w.write_all(&(node as i64).to_le_bytes())?;
                }
            }
        }
    }
    block(&mut w, 8 * n_cells)?;
    for cell in 1..=n_cells as i64 {
        w.write_all(&(4 * cell).to_le_bytes())?;
    }
    block(&mut w, n_cells)?;
    const VTK_QUAD: u8 = 9;
    w.write_all(&vec![VTK_QUAD; n_cells])?;

    w.write_all(b"\n</AppendedData>\n</VTKFile>\n")?;
    w.flush()
}

/// Incremental ParaView time series: numbered `.vtu` frames plus a `.pvd` index.
///
/// The index is rewritten after every frame, so an interrupted run leaves a readable series.
#[derive(Debug)]
pub struct PvdSeries {
    dir: PathBuf,
    prefix: String,
    datasets: String,
    n_frames: usize,
}

impl PvdSeries {
    /// Creates `out_dir` if needed and starts an empty series named `prefix`.
    /// # Errors
    /// Returns an `io::Error` if the directory cannot be created.
    pub fn create(out_dir: impl Into<PathBuf>, prefix: &str) -> io::Result<Self> {
        let dir = out_dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            prefix: prefix.to_string(),
            datasets: String::new(),
            n_frames: 0,
        })
    }

    /// Writes `{prefix}_{index:04}.vtu` with `fields` and adds it to `{prefix}.pvd` at `time`.
    /// # Errors
    /// Same as [`write_vtu`].
    pub fn push<T: FloatScalar>(
        &mut self,
        time: f64,
        mesh: &CubedSphereMesh<T>,
        fields: &[(&str, &[T])],
    ) -> io::Result<()> {
        let file = format!("{}_{:04}.vtu", self.prefix, self.n_frames);
        write_vtu(self.dir.join(&file), mesh, fields)?;
        let _ = writeln!(
            self.datasets,
            "    <DataSet timestep=\"{time:.12e}\" group=\"\" part=\"0\" file=\"{file}\"/>"
        );
        self.n_frames += 1;
        fs::write(
            self.path(),
            format!(
                "<?xml version=\"1.0\"?>\n\
                 <VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n  \
                 <Collection>\n{}  </Collection>\n</VTKFile>\n",
                self.datasets
            ),
        )
    }

    /// Location of the `.pvd` index file.
    pub fn path(&self) -> PathBuf {
        self.dir.join(format!("{}.pvd", self.prefix))
    }

    /// Number of frames written so far.
    pub fn n_frames(&self) -> usize {
        self.n_frames
    }
}

/// Writes already collected `(time, state)` frames as a [`PvdSeries`] with the field name `"phi"`.
///
/// # Errors
///
/// Same as [`write_vtu`].
pub fn write_pvd_series<T: FloatScalar>(
    out_dir: impl AsRef<Path>,
    prefix: &str,
    mesh: &CubedSphereMesh<T>,
    frames: &[(f64, &[T])],
) -> io::Result<()> {
    let mut series = PvdSeries::create(out_dir.as_ref(), prefix)?;
    for &(time, state) in frames {
        series.push(time, mesh, &[("phi", state)])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubesphere_core::{MeshConfig, ProjectionKind};

    #[test]
    fn test_write_vtu_and_pvd_series_roundtrip() {
        let mesh = CubedSphereMesh::<f64>::from_config(MeshConfig {
            radius: 1.0,
            num_elem_per_face: 2,
            poly_order: 3,
            projection: ProjectionKind::Equiangular,
        });
        let phi0 = vec![1.0_f64; mesh.total_nodes];
        let phi1 = vec![2.0_f64; mesh.total_nodes];

        let dir = std::env::temp_dir().join(format!("cs_io_vtk_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let vtu_path = dir.join("single.vtu");
        write_vtu(
            &vtu_path,
            &mesh,
            &[("phi", &phi0), ("sqrt_g", &mesh.sqrt_g)],
        )
        .unwrap();
        let bytes = fs::read(&vtu_path).unwrap();
        let vtu_xml = String::from_utf8_lossy(&bytes);
        assert!(vtu_xml.contains("<VTKFile type=\"UnstructuredGrid\""));
        let expected_cells = mesh.n_elems * 3 * 3;
        assert!(vtu_xml.contains(&format!(
            "NumberOfPoints=\"{}\" NumberOfCells=\"{expected_cells}\"",
            mesh.total_nodes
        )));
        assert!(vtu_xml.contains("Name=\"phi\""));
        assert!(vtu_xml.contains("Name=\"sqrt_g\""));

        // The appended blocks sit at their declared offsets and hold the exact values.
        let marker = b"<AppendedData encoding=\"raw\">\n_";
        let start = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .unwrap()
            + marker.len();
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let block = 8 * mesh.total_nodes;
        let sqrt_g_at = start + 8 + block;
        assert!(vtu_xml.contains(&format!(
            "Name=\"sqrt_g\" format=\"appended\" offset=\"{}\"",
            8 + block
        )));
        assert_eq!(u64_at(start), block as u64);
        assert_eq!(u64_at(sqrt_g_at), block as u64);
        for (k, v) in mesh.sqrt_g.iter().enumerate() {
            assert_eq!(u64_at(sqrt_g_at + 8 + 8 * k), v.to_bits());
        }
        let cells_at = sqrt_g_at + 8 + block + 8 + 3 * block;
        assert_eq!(u64_at(cells_at), 32 * expected_cells as u64);
        let types_at = cells_at + 8 + 32 * expected_cells + 8 + 8 * expected_cells;
        assert_eq!(u64_at(types_at), expected_cells as u64);
        assert!(bytes[types_at + 8 + expected_cells..].starts_with(b"\n</AppendedData>"));

        write_pvd_series(&dir, "traj", &mesh, &[(0.0, &phi0), (0.5, &phi1)]).unwrap();
        let pvd_xml = fs::read_to_string(dir.join("traj.pvd")).unwrap();
        assert!(pvd_xml.contains("<VTKFile type=\"Collection\""));
        assert!(pvd_xml.contains("file=\"traj_0000.vtu\""));
        assert!(pvd_xml.contains("file=\"traj_0001.vtu\""));
        assert!(dir.join("traj_0000.vtu").exists());
        assert!(dir.join("traj_0001.vtu").exists());

        // Mismatched field length must return InvalidInput
        let bad_err = write_vtu(&vtu_path, &mesh, &[("bad", &[1.0_f64; 3])]).unwrap_err();
        assert_eq!(bad_err.kind(), io::ErrorKind::InvalidInput);

        let _ = fs::remove_dir_all(&dir);
    }
}
