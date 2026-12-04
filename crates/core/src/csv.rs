//! Reading datasets from CSV files.
//!
//! ```
//! # use rubigo_core::csv::Csv;
//! let text = "length,width,species\n5.1,3.5,setosa\n7.0,3.2,versicolor\n";
//! let data = Csv::parse(text, b',', true).unwrap().classification(None).unwrap();
//! assert_eq!(data.nfeatures(), 2);
//! assert_eq!(data.target_names(), ["setosa", "versicolor"]);
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::matrix::Matrix;

/// A parsed CSV table of text cells.
#[derive(Clone, Debug)]
pub struct Csv {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
    /// The file line each row came from, for error messages.
    lines: Vec<usize>,
}

impl Csv {
    /// Reads a file. The format is taken from the first line that is not blank or a
    /// `#` comment: the delimiter is `;` or a tab if that line contains one and no comma
    /// (outside quotes), otherwise `,`. A first line with any non-numeric cell is a header.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::parse(format!("cannot read {}: {e}", path.display())))?;
        let text = strip_bom(&text);
        let first = text.lines().find(|l| !is_skipped(l)).unwrap_or("");
        let unquoted = unquoted_chars(first);
        let delimiter = if unquoted.contains(',') {
            b','
        } else if unquoted.contains(';') {
            b';'
        } else if unquoted.contains('\t') {
            b'\t'
        } else {
            b','
        };
        let has_header = split_line(first, delimiter)
            .iter()
            .any(|c| c.trim().parse::<f64>().is_err());
        Self::parse(text, delimiter, has_header)
    }

    /// Parses CSV text. Fields may be quoted with `"` (a doubled `""` is a quote); blank
    /// lines and lines starting with `#` are skipped.
    pub fn parse(text: &str, delimiter: u8, has_header: bool) -> Result<Self> {
        let mut header = Vec::new();
        let mut rows = Vec::new();
        let mut lines = Vec::new();
        for (number, line) in strip_bom(text).lines().enumerate().map(|(i, l)| (i + 1, l)) {
            if is_skipped(line) {
                continue;
            }
            let cells: Vec<String> = split_line(line, delimiter)
                .into_iter()
                .map(|c| c.trim().to_string())
                .collect();
            if has_header && header.is_empty() {
                header = cells;
                continue;
            }
            let width = if header.is_empty() {
                rows.first().map_or(cells.len(), Vec::len)
            } else {
                header.len()
            };
            if cells.len() != width {
                return Err(Error::parse(format!(
                    "line {number}: {} fields, expected {width}",
                    cells.len()
                )));
            }
            rows.push(cells);
            lines.push(number);
        }
        if header.is_empty() {
            let width = rows.first().map_or(0, Vec::len);
            header = (0..width).map(|i| format!("x{i}")).collect();
        }
        Ok(Self {
            header,
            rows,
            lines,
        })
    }

    pub fn header(&self) -> &[String] {
        &self.header
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Finds a column by name, by 0-based index, or `None` for the last column.
    pub fn column_index(&self, column: Option<&str>) -> Result<usize> {
        let Some(column) = column else {
            return self.header.len().checked_sub(1).ok_or(Error::EmptyDataset);
        };
        if let Some(i) = self.header.iter().position(|h| h == column) {
            return Ok(i);
        }
        match column.parse::<usize>() {
            Ok(i) if i < self.header.len() => Ok(i),
            _ => Err(Error::parse(format!(
                "no column `{column}` (columns: {})",
                self.header.join(", ")
            ))),
        }
    }

    fn records(&self, skip: Option<usize>) -> Result<Matrix> {
        let cols: Vec<usize> = (0..self.header.len())
            .filter(|&c| Some(c) != skip)
            .collect();
        let mut data = Vec::with_capacity(self.rows.len() * cols.len());
        for (row, line) in self.rows.iter().zip(&self.lines) {
            for &c in &cols {
                data.push(parse_number(&row[c], *line, &self.header[c])?);
            }
        }
        Ok(Matrix::new(self.rows.len(), cols.len(), data))
    }

    fn feature_names(&self, skip: Option<usize>) -> Vec<String> {
        self.header
            .iter()
            .enumerate()
            .filter(|(c, _)| Some(*c) != skip)
            .map(|(_, h)| h.clone())
            .collect()
    }

    /// All columns as features, no targets.
    pub fn unlabeled(&self) -> Result<Dataset<()>> {
        Ok(Dataset::from(self.records(None)?).with_feature_names(self.feature_names(None)))
    }

    /// A regression dataset whose target is `target` (see [`Csv::column_index`]).
    pub fn regression(&self, target: Option<&str>) -> Result<Dataset<f64>> {
        let t = self.column_index(target)?;
        let y = self
            .rows
            .iter()
            .zip(&self.lines)
            .map(|(row, line)| parse_number(&row[t], *line, &self.header[t]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Dataset::new(self.records(Some(t))?, y)
            .with_feature_names(self.feature_names(Some(t)))
            .with_target_names([self.header[t].clone()]))
    }

    /// A classification dataset whose target is `target`. Class labels can be any text;
    /// they are numbered in sorted order and kept as the target names.
    pub fn classification(&self, target: Option<&str>) -> Result<Dataset<usize>> {
        let t = self.column_index(target)?;
        let mut classes = BTreeMap::new();
        for row in &self.rows {
            classes.entry(row[t].clone()).or_insert(0usize);
        }
        // Numeric labels sort numerically ("2" before "10"), others alphabetically.
        let mut names: Vec<String> = classes.into_keys().collect();
        if names.iter().all(|n| n.parse::<f64>().is_ok()) {
            names.sort_by(|a, b| {
                a.parse::<f64>()
                    .unwrap_or(0.0)
                    .total_cmp(&b.parse::<f64>().unwrap_or(0.0))
            });
        }
        let index: BTreeMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let y = self.rows.iter().map(|row| index[row[t].as_str()]).collect();
        Ok(Dataset::new(self.records(Some(t))?, y)
            .with_feature_names(self.feature_names(Some(t)))
            .with_target_names(names))
    }
}

fn parse_number(cell: &str, line: usize, column: &str) -> Result<f64> {
    if cell.is_empty() {
        return Err(Error::parse(format!(
            "line {line}: missing value in column `{column}`"
        )));
    }
    cell.parse::<f64>().map_err(|_| {
        Error::parse(format!(
            "line {line}: `{cell}` in column `{column}` is not a number"
        ))
    })
}

/// Drops a UTF-8 byte order mark, which spreadsheet programs often write.
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// Blank lines and `#` comments carry no data.
fn is_skipped(line: &str) -> bool {
    line.trim().is_empty() || line.starts_with('#')
}

/// The characters of `line` that are outside `"` quotes.
fn unquoted_chars(line: &str) -> String {
    let mut quoted = false;
    line.chars()
        .filter(|&c| {
            if c == '"' {
                quoted = !quoted;
            }
            !quoted && c != '"'
        })
        .collect()
}

/// Quotes a cell when it contains a delimiter, a quote or a line break.
fn quote_cell(cell: &str) -> String {
    if cell.contains([',', ';', '\t', '"', '\n', '\r']) {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

fn split_line(line: &str, delimiter: u8) -> Vec<String> {
    let delimiter = delimiter as char;
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cell.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            c if c == delimiter && !quoted => cells.push(std::mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    cells.push(cell);
    cells
}

/// Writes records (and optionally a target column) as CSV text.
pub fn to_csv_string(records: &Matrix, header: &[String], targets: Option<&[String]>) -> String {
    let header: Vec<String> = header.iter().map(|h| quote_cell(h)).collect();
    let mut out = header.join(",");
    out.push('\n');
    for (i, row) in records.iter_rows().enumerate() {
        let mut cells: Vec<String> = row.iter().map(f64::to_string).collect();
        if let Some(t) = targets {
            cells.push(quote_cell(&t[i]));
        }
        out += &cells.join(",");
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quotes_headers_and_targets() {
        let text = "a,b,\"label, quoted\"\n1,2,x\n3,4,\"y\"\n\n# comment\n5,6,x\n";
        let csv = Csv::parse(text, b',', true).unwrap();
        assert_eq!(csv.header()[2], "label, quoted");
        let d = csv.classification(None).unwrap();
        assert_eq!(d.targets(), &[0, 1, 0]);
        assert_eq!(d.records().row(1), &[3.0, 4.0]);
        let numeric = Csv::parse("a,b\n1,2\n3,4\n5,6\n", b',', true).unwrap();
        let r = numeric.regression(Some("a")).unwrap();
        assert_eq!(r.targets(), &[1.0, 3.0, 5.0]);
        assert_eq!(r.feature_names(), vec!["b".to_string()]);
        assert!(csv.regression(Some("nope")).is_err());
    }

    #[test]
    fn numeric_labels_sort_numerically() {
        let csv = Csv::parse("1,10\n2,2\n3,1\n", b',', false).unwrap();
        let d = csv.classification(None).unwrap();
        assert_eq!(d.target_names(), ["1", "2", "10"]);
        assert_eq!(d.targets(), &[2, 1, 0]);
    }

    fn read_text(name: &str, text: &str) -> Csv {
        let path = std::env::temp_dir().join(format!("rubigo-csv-{}-{name}", std::process::id()));
        std::fs::write(&path, text).unwrap();
        let csv = Csv::read(&path);
        let _ = std::fs::remove_file(&path);
        csv.unwrap()
    }

    #[test]
    fn read_detects_format_from_the_first_content_line() {
        // Leading blank line and comment: no header row is lost to them.
        let csv = read_text("blank", "\n# made by hand\n1,2\n3,4\n5,6\n");
        assert_eq!(csv.len(), 3);
        assert_eq!(csv.header(), ["x0", "x1"]);
        let csv = read_text("comment", "# notes\na;b\n1;2\n");
        assert_eq!(csv.header(), ["a", "b"]);
        assert_eq!(csv.len(), 1);
        // A comma inside a quoted header cell does not make `,` the delimiter.
        let csv = read_text("quoted", "\"a, b\";c\n1;2\n");
        assert_eq!(csv.header(), ["a, b", "c"]);
    }

    #[test]
    fn byte_order_mark_is_not_part_of_the_first_name() {
        let csv = read_text("bom", "\u{feff}a,b\n1,2\n");
        assert_eq!(csv.header(), ["a", "b"]);
        let csv = Csv::parse("\u{feff}a,b\n1,2\n", b',', true).unwrap();
        assert_eq!(csv.column_index(Some("a")).unwrap(), 0);
    }

    #[test]
    fn written_csv_round_trips_cells_that_need_quotes() {
        let records = Matrix::from_rows(&[[1.0, 2.0]]);
        let header = [
            "x,1".to_string(),
            "say \"hi\"".to_string(),
            "label".to_string(),
        ];
        let targets = ["a,b".to_string()];
        let text = to_csv_string(&records, &header, Some(&targets));
        let csv = Csv::parse(&text, b',', true).unwrap();
        assert_eq!(csv.header(), header);
        let d = csv.classification(None).unwrap();
        assert_eq!(d.target_names(), ["a,b"]);
        assert_eq!(d.records().row(0), &[1.0, 2.0]);
    }

    #[test]
    fn reports_bad_cells_with_line_numbers() {
        let csv = Csv::parse("a,b\n1,2\nfoo,3\n", b',', true).unwrap();
        let err = csv.regression(None).unwrap_err().to_string();
        assert!(err.contains("line 3"), "{err}");
        assert!(Csv::parse("a,b\n1,2,3\n", b',', true).is_err());
    }
}
