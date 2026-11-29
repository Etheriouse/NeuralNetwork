use std::fmt;
use faer::Mat;

pub fn fmt_matrix(
    f: &mut fmt::Formatter<'_>,
    matrix: &Mat<f32>,
) -> fmt::Result {
    for i in 0..matrix.nrows() {
        write!(f, "    [")?;

        for j in 0..matrix.ncols() {
            if j > 0 {
                write!(f, ", ")?;
            }

            write!(f, "{:>8.3}", matrix[(i, j)])?;
        }

        writeln!(f, " ]")?;
    }

    Ok(())
}