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
    /// Whether features may have gaps, read as NaN.
    allow_missing: bool,
}

impl Csv {
    /// Reads a file. The format is taken from the first line that is not blank or a
    /// `#` comment: the delimiter is `;` or a tab if that line contains one and no comma
    /// (outside quotes), otherwise `,`. A first line with any cell that is neither a number
    /// nor a missing value (see [`Csv::allow_missing`]) is a header.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::parse(format!("cannot read {}: {e}", path.display())))?;
        let text = strip_bom(&text);
        let used = match Records::new(text, |c| matches!(c, ',' | ';' | '\t')).next() {
            Some(record) => record?.delimiters,
            None => String::new(),
        };
        let delimiter = (*b",;\t")
            .into_iter()
            .find(|&d| used.contains(d as char))
            .unwrap_or(b',');
        let has_header = match Records::new(text, |c| c == delimiter as char).next() {
            Some(record) => record?
                .cells
                .iter()
                .any(|c| !is_missing(c) && c.parse::<f64>().is_err()),
            None => false,
        };
        Self::parse(text, delimiter, has_header)
    }

    /// Parses CSV text. Fields may be quoted with `"` (a doubled `""` is a quote), and quoted
    /// fields may contain line breaks. A `"` after other text in a field is an ordinary
    /// character. Spaces around fields, blank lines and lines starting with `#` are skipped.
    ///
    /// # Errors
    ///
    /// Rows with different numbers of fields, or a quote that is never closed.
    pub fn parse(text: &str, delimiter: u8, has_header: bool) -> Result<Self> {
        let mut header = Vec::new();
        let mut rows = Vec::new();
        let mut lines = Vec::new();
        for record in Records::new(strip_bom(text), |c| c == delimiter as char) {
            let Record { cells, line, .. } = record?;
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
                    "line {line}: {} fields, expected {width}",
                    cells.len()
                )));
            }
            rows.push(cells);
            lines.push(line);
        }
        if header.is_empty() {
            let width = rows.first().map_or(0, Vec::len);
            header = (0..width).map(|i| format!("x{i}")).collect();
        }
        Ok(Self {
            header,
            rows,
            lines,
            allow_missing: false,
        })
    }

    /// Whether features may have missing values (default: no, they are an error). If so,
    /// an empty cell, `NA`, `N/A`, `NaN`, `null`, `none` or `?`, in any case, becomes NaN,
    /// which `SimpleImputer` from `rubigo-preprocessing` fills in. Targets must always be
    /// present.
    ///
    /// ```
    /// # use rubigo_core::csv::Csv;
    /// let csv = Csv::parse("a,b,y\n1,,0\nNA,4,1\n", b',', true).unwrap();
    /// assert!(csv.regression(None).is_err());
    /// let data = csv.allow_missing(true).regression(None).unwrap();
    /// assert!(data.records()[(0, 1)].is_nan() && data.records()[(1, 0)].is_nan());
    /// ```
    pub fn allow_missing(mut self, allow: bool) -> Self {
        self.allow_missing = allow;
        self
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
                data.push(if self.allow_missing && is_missing(&row[c]) {
                    f64::NAN
                } else {
                    parse_number(&row[c], *line, &self.header[c])?
                });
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
    /// they are numbered in sorted order and kept as the target names. An empty label is a
    /// missing value, which is an error.
    pub fn classification(&self, target: Option<&str>) -> Result<Dataset<usize>> {
        let t = self.column_index(target)?;
        let mut classes = BTreeMap::new();
        for (row, line) in self.rows.iter().zip(&self.lines) {
            if row[t].is_empty() {
                return Err(missing_value(*line, &self.header[t]));
            }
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

/// Whether a cell stands for a missing value.
fn is_missing(cell: &str) -> bool {
    const MARKERS: [&str; 7] = ["", "na", "n/a", "nan", "null", "none", "?"];
    MARKERS.iter().any(|m| cell.eq_ignore_ascii_case(m))
}

fn parse_number(cell: &str, line: usize, column: &str) -> Result<f64> {
    if cell.is_empty() {
        return Err(missing_value(line, column));
    }
    cell.parse::<f64>().map_err(|_| {
        Error::parse(format!(
            "line {line}: `{cell}` in column `{column}` is not a number"
        ))
    })
}

fn missing_value(line: usize, column: &str) -> Error {
    Error::parse(format!("line {line}: missing value in column `{column}`"))
}

/// Drops a UTF-8 byte order mark, which spreadsheet programs often write.
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// Blank lines and `#` comments carry no data.
fn is_skipped(line: &str) -> bool {
    line.trim().is_empty() || line.starts_with('#')
}

/// Quotes a cell when it contains a delimiter, a quote or a line break, or starts with a
/// `#`, which would turn its line into a comment.
fn quote_cell(cell: &str) -> String {
    if cell.starts_with('#') || cell.contains([',', ';', '\t', '"', '\n', '\r']) {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

/// One row of a CSV file, which spans several lines when a quoted cell contains line breaks.
struct Record {
    /// The cells, without surrounding whitespace.
    cells: Vec<String>,
    /// The line the row starts on, counting from 1.
    line: usize,
    /// The delimiters found between the cells.
    delimiters: String,
}

/// Splits CSV text into rows, skipping blank lines and comments.
struct Records<'a, F> {
    rest: &'a str,
    /// The line `rest` starts on.
    line: usize,
    is_delimiter: F,
}

impl<'a, F: Fn(char) -> bool> Records<'a, F> {
    fn new(text: &'a str, is_delimiter: F) -> Self {
        Self {
            rest: text,
            line: 1,
            is_delimiter,
        }
    }
}

impl<F: Fn(char) -> bool> Iterator for Records<'_, F> {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.rest.is_empty() {
            let end = self.rest.find('\n').map_or(self.rest.len(), |i| i + 1);
            if !is_skipped(&self.rest[..end]) {
                break;
            }
            self.rest = &self.rest[end..];
            self.line += 1;
        }
        if self.rest.is_empty() {
            return None;
        }

        let start = self.line;
        let (mut cells, mut delimiters) = (Vec::new(), String::new());
        let mut cell = String::new();
        // A cell is quoted only if the quote is the first thing in it: 5" is five inches.
        let (mut in_quotes, mut was_quoted, mut opened) = (false, false, start);
        let mut end = self.rest.len();
        let mut chars = self.rest.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            if in_quotes {
                match c {
                    '"' if chars.next_if(|&(_, next)| next == '"').is_some() => cell.push('"'),
                    '"' => in_quotes = false,
                    c => {
                        self.line += usize::from(c == '\n');
                        cell.push(c);
                    }
                }
            } else if c == '"' && !was_quoted && cell.trim().is_empty() {
                (in_quotes, was_quoted, opened) = (true, true, self.line);
                cell.clear();
            } else if c == '\n' {
                end = i + 1;
                break;
            } else if (self.is_delimiter)(c) {
                delimiters.push(c);
                cells.push(cell.trim().to_string());
                cell.clear();
                was_quoted = false;
            } else {
                cell.push(c);
            }
        }
        if in_quotes {
            self.rest = "";
            return Some(Err(Error::parse(format!(
                "line {opened}: the quote opened here is never closed"
            ))));
        }
        cells.push(cell.trim().to_string());
        self.rest = &self.rest[end..];
        self.line += 1;
        Some(Ok(Record {
            cells,
            line: start,
            delimiters,
        }))
    }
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

    #[test]
    fn quoted_cells_may_contain_line_breaks() {
        let targets = ["two\nlines".to_string(), "# no comment".to_string()];
        let records = Matrix::from_rows(&[[1.0], [2.0]]);
        let header = ["#x".to_string(), "label".to_string()];
        let text = to_csv_string(&records, &header, Some(&targets));
        let csv = Csv::parse(&text, b',', true).unwrap();
        assert_eq!(csv.header(), header);
        let d = csv.classification(None).unwrap();
        assert_eq!(d.target_names(), ["# no comment", "two\nlines"]);
        assert_eq!(d.targets(), &[1, 0]);
        // Line numbers after a multi-line cell still refer to the file.
        let csv = Csv::parse("a,b\n\"x\ny\",1\nz,oops\n", b',', true).unwrap();
        let err = csv.regression(None).unwrap_err().to_string();
        assert!(err.contains("line 4"), "{err}");
        let csv = read_text("multi-line", "\"a\nb\";c\r\n1;2\r\n");
        assert_eq!(csv.header(), ["a\nb", "c"]);
        assert_eq!(csv.len(), 1);
    }

    #[test]
    fn quotes_inside_a_cell_are_text() {
        let csv = Csv::parse("1,5\" pipe\n2,6\" pipe\n3, \"7\"\" pipe\"\n", b',', false).unwrap();
        assert_eq!(csv.len(), 3);
        let d = csv.classification(None).unwrap();
        assert_eq!(d.target_names(), ["5\" pipe", "6\" pipe", "7\" pipe"]);
    }

    #[test]
    fn unclosed_quotes_are_errors() {
        let err = Csv::parse("a,b\n1,\"x\n2,y\n", b',', true).unwrap_err();
        assert!(err.to_string().contains("line 2"), "{err}");
    }

    #[test]
    fn a_first_row_with_a_missing_value_is_not_a_header() {
        let csv = read_text("missing", "1,,3\n4,5,6\n");
        assert_eq!(csv.len(), 2);
        let err = csv.unlabeled().unwrap_err().to_string();
        assert!(err.contains("line 1: missing value"), "{err}");
        // An unnamed index column is still part of a header.
        let csv = read_text("index", ",a,b\n0,1,2\n");
        assert_eq!(csv.header(), ["", "a", "b"]);
    }

    #[test]
    fn missing_labels_are_errors() {
        let csv = Csv::parse("a,b\n1,x\n2,\n", b',', true).unwrap();
        let err = csv.classification(None).unwrap_err().to_string();
        assert!(err.contains("line 3: missing value in column `b`"), "{err}");
    }

    #[test]
    fn missing_features_become_nan_only_when_allowed() {
        let csv = Csv::parse("a,b,y\n1,,0\nn/a,?,1\n3,4,1\n", b',', true).unwrap();
        assert!(csv.unlabeled().is_err());
        let csv = csv.allow_missing(true);
        let data = csv.classification(None).unwrap();
        let missing: Vec<bool> = data
            .records()
            .as_slice()
            .iter()
            .map(|v| v.is_nan())
            .collect();
        assert_eq!(missing, [false, true, true, true, false, false]);
        // A target must be there, and other text is still an error.
        assert!(csv.regression(Some("b")).is_err());
        let text = Csv::parse("a,y\nhello,0\n", b',', true).unwrap();
        assert!(text.allow_missing(true).regression(None).is_err());
    }
}
