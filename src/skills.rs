//! Skills: instructions an agent loads on demand (PHP's `Laravel\Ai\Skills\Skill`).
//!
//! A skill lives in a directory holding a `SKILL.md` file: YAML frontmatter with the skill's
//! `name` and `description`, then the instructions. Files beside `SKILL.md` are bundled with the
//! skill, and the agent reads them through [`crate::tools::LoadSkill`].

use std::path::{Path, PathBuf};
use std::sync::Arc;

use indexmap::IndexMap;

use crate::Error;

/// A skill: its name, the description the agent picks it by, and the instructions it loads.
#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub instructions: String,
    /// Bundled files held in memory, by path. When there are none, the files in
    /// [`Skill::path`] are bundled instead.
    pub files: IndexMap<String, Vec<u8>>,
    /// The directory the skill was read from.
    pub path: Option<PathBuf>,
}

impl Skill {
    pub fn new(name: impl Into<String>, description: impl Into<String>, instructions: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            instructions: instructions.into(),
            files: IndexMap::new(),
            path: None,
        }
    }

    /// Bundle files held in memory with the skill.
    pub fn with_files<K: Into<String>, V: Into<Vec<u8>>>(mut self, files: impl IntoIterator<Item = (K, V)>) -> Self {
        self.files.extend(files.into_iter().map(|(path, contents)| (path.into(), contents.into())));
        self
    }

    /// The directory whose files are bundled with the skill.
    pub fn with_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// PHP's `Skill::fromDirectory()`: the skill in `directory`'s `SKILL.md`, or `None` when
    /// there is no `SKILL.md`, it has no frontmatter, or the frontmatter has no description. A
    /// skill without a name is named after its directory.
    ///
    /// Fails, naming the file, when the frontmatter is not valid YAML. The frontmatter is read
    /// with a small YAML reader that understands a mapping of scalars: plain, quoted and block
    /// scalars, with comments.
    pub fn from_directory(directory: impl AsRef<Path>) -> Result<Option<Skill>, Error> {
        let directory = directory.as_ref();
        let file = directory.join("SKILL.md");

        if !file.is_file() {
            return Ok(None);
        }

        let contents = std::fs::read(&file).map_err(|e| Error::Runtime(e.to_string()))?;
        let contents = String::from_utf8_lossy(&contents);

        let Some((frontmatter, body)) = split_frontmatter(&contents) else {
            return Ok(None);
        };

        let values = yaml::parse(frontmatter).map_err(|error| {
            let shown = std::fs::canonicalize(&file).unwrap_or_else(|_| file.clone());
            Error::Parse(error.in_file(&shown.display().to_string()))
        })?;

        let description = match values.get("description") {
            Some(yaml::Value::String(description)) if !description.trim().is_empty() => description.clone(),
            _ => return Ok(None),
        };

        let name = match values.get("name") {
            Some(yaml::Value::String(name) | yaml::Value::Scalar(name)) if !name.trim().is_empty() => name.clone(),
            _ => directory.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        };

        Ok(Some(Skill {
            name,
            description,
            instructions: php_trim(body).to_string(),
            files: IndexMap::new(),
            path: Some(directory.to_path_buf()),
        }))
    }
}

/// Where a [`crate::tools::LoadSkill`] finds skills (PHP's `Closure|Skill|string` sources).
#[derive(Clone)]
pub enum SkillSource {
    /// A skill itself.
    Skill(Skill),
    /// A directory holding one skill directory per skill.
    Directory(PathBuf),
    /// A closure called once, when the skills are first needed.
    Using(Arc<dyn Fn() -> Vec<Skill> + Send + Sync>),
    /// The application's `resources/skills` directory, the default when no source is given.
    Resources,
}

impl SkillSource {
    /// Skills from a closure, called when the skills are first needed.
    pub fn using(skills: impl Fn() -> Vec<Skill> + Send + Sync + 'static) -> Self {
        SkillSource::Using(Arc::new(skills))
    }
}

impl std::fmt::Debug for SkillSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SkillSource::Skill(skill) => f.debug_tuple("Skill").field(&skill.name).finish(),
            SkillSource::Directory(path) => f.debug_tuple("Directory").field(path).finish(),
            SkillSource::Using(_) => f.write_str("Using(..)"),
            SkillSource::Resources => f.write_str("Resources"),
        }
    }
}

impl From<Skill> for SkillSource {
    fn from(skill: Skill) -> Self {
        SkillSource::Skill(skill)
    }
}

impl From<PathBuf> for SkillSource {
    fn from(path: PathBuf) -> Self {
        SkillSource::Directory(path)
    }
}

impl From<&Path> for SkillSource {
    fn from(path: &Path) -> Self {
        SkillSource::Directory(path.to_path_buf())
    }
}

impl From<&str> for SkillSource {
    fn from(path: &str) -> Self {
        SkillSource::Directory(path.into())
    }
}

impl From<String> for SkillSource {
    fn from(path: String) -> Self {
        SkillSource::Directory(path.into())
    }
}

/// PHP's `trim()`: strips spaces, tabs, line breaks, NUL and vertical tabs.
pub(crate) fn php_trim(text: &str) -> &str {
    text.trim_matches([' ', '\t', '\n', '\r', '\0', '\x0B'])
}

/// The length of the line break `text` starts with, if any (PCRE's `\R`).
fn line_break(text: &str) -> Option<usize> {
    if text.starts_with("\r\n") {
        Some(2)
    } else if text.starts_with(['\n', '\r', '\x0B', '\x0C', '\u{85}', '\u{2028}', '\u{2029}']) {
        text.chars().next().map(char::len_utf8)
    } else {
        None
    }
}

/// PHP's `/\A---\R(.*?)\R---\R?(.*)\z/s`: the frontmatter and the body after it.
fn split_frontmatter(contents: &str) -> Option<(&str, &str)> {
    let rest = contents.strip_prefix("---")?;
    let start = 3 + line_break(rest)?;

    for (offset, _) in contents[start..].char_indices() {
        let at = start + offset;
        let Some(length) = line_break(&contents[at..]) else { continue };
        let Some(after) = contents[at + length..].strip_prefix("---") else { continue };
        let body = line_break(after).map_or(after, |n| &after[n..]);

        return Some((&contents[start..at], body));
    }

    None
}

/// The little YAML a skill's frontmatter needs: a mapping of scalars.
mod yaml {
    use indexmap::IndexMap;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        String(String),
        /// A number or boolean, as written.
        Scalar(String),
        Null,
        /// A sequence or mapping.
        Other,
    }

    pub struct ParseError {
        line: usize,
        snippet: String,
        message: String,
    }

    impl ParseError {
        fn new(line: usize, snippet: &str, message: &str) -> Self {
            Self { line, snippet: snippet.trim().to_string(), message: message.to_string() }
        }

        /// Symfony's message once the parsed file is set.
        pub fn in_file(&self, file: &str) -> String {
            // The frontmatter starts on the file's second line.
            format!("{} in \"{}\" at line {} (near \"{}\").", self.message, file, self.line + 2, self.snippet)
        }
    }

    fn indent(line: &str) -> usize {
        line.len() - line.trim_start_matches(' ').len()
    }

    fn blank(line: &str) -> bool {
        line.trim().is_empty()
    }

    /// Strips a ` #` comment from a plain scalar's line.
    fn without_comment(text: &str) -> &str {
        if text.starts_with('#') {
            return "";
        }
        match text.find(" #").or_else(|| text.find("\t#")) {
            Some(at) => &text[..at],
            None => text,
        }
    }

    pub fn parse(source: &str) -> Result<IndexMap<String, Value>, ParseError> {
        let lines: Vec<&str> = source.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)).collect();
        let mut values = IndexMap::new();
        let mut i = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.is_empty() || trimmed.starts_with('#') {
                i += 1;
                continue;
            }
            if line.starts_with('\t') {
                return Err(ParseError::new(i, line, "A YAML file cannot contain tabs as indentation"));
            }
            if indent(line) > 0 {
                return Err(ParseError::new(i, line, "Indentation problem"));
            }
            if line == "-" || line.starts_with("- ") {
                // A sequence, not a mapping: no skill fields.
                return Ok(IndexMap::new());
            }

            let (key, rest) = key(line).ok_or_else(|| ParseError::new(i, line, "Unable to parse"))?;
            if values.contains_key(&key) {
                return Err(ParseError::new(i, line, &format!("Duplicate key \"{key}\" detected")));
            }

            let (value, next) = value(&lines, i, rest.trim_start())?;
            values.insert(key, value);
            i = next;
        }

        Ok(values)
    }

    /// A mapping key and the text after its colon.
    fn key(line: &str) -> Option<(String, &str)> {
        if let Some(quote @ ('"' | '\'')) = line.chars().next() {
            let end = line[1..].find(quote)? + 1;
            let rest = line[end + 1..].trim_start().strip_prefix(':')?;
            return (rest.is_empty() || rest.starts_with([' ', '\t'])).then(|| (line[1..end].to_string(), rest));
        }

        let bytes = line.as_bytes();
        let at = (0..bytes.len()).find(|&n| bytes[n] == b':' && (n + 1 == bytes.len() || bytes[n + 1] == b' ' || bytes[n + 1] == b'\t'))?;
        Some((line[..at].trim_end().to_string(), &line[at + 1..]))
    }

    /// The lines after `start` that belong to its value: blank or indented ones.
    fn continuation(lines: &[&str], start: usize) -> usize {
        let mut end = start + 1;
        while end < lines.len() && (blank(lines[end]) || indent(lines[end]) > 0) {
            end += 1;
        }
        // Trailing blank lines belong to no one.
        while end > start + 1 && blank(lines[end - 1]) {
            end -= 1;
        }
        end
    }

    fn value(lines: &[&str], at: usize, rest: &str) -> Result<(Value, usize), ParseError> {
        let end = continuation(lines, at);

        match rest.chars().next() {
            None | Some('#') => {
                let nested = (at + 1..end).any(|n| !lines[n].trim_start().starts_with('#'));
                let sequence = end == at + 1 && lines.get(at + 1).is_some_and(|l| l.starts_with("- ") || *l == "-");
                if sequence {
                    let mut next = at + 1;
                    while next < lines.len() && (lines[next].starts_with('-') || indent(lines[next]) > 0 || blank(lines[next])) {
                        next += 1;
                    }
                    return Ok((Value::Other, next));
                }
                Ok((if nested { Value::Other } else { Value::Null }, end))
            }
            Some(quote @ ('"' | '\'')) => quoted(lines, at, rest, quote),
            Some(style @ ('|' | '>')) => block(lines, at, &rest[1..], style, end),
            Some('[' | '{') => Ok((Value::Other, end)),
            _ => plain(lines, at, rest, end),
        }
    }

    fn quoted(lines: &[&str], at: usize, rest: &str, quote: char) -> Result<(Value, usize), ParseError> {
        let mut raw = String::new();
        let mut current = &rest[1..];
        let mut line = at;

        loop {
            let mut chars = current.char_indices().peekable();
            let mut closed = None;

            while let Some((n, c)) = chars.next() {
                if quote == '"' && c == '\\' {
                    chars.next();
                } else if c == quote {
                    if quote == '\'' && chars.peek().is_some_and(|&(_, c)| c == '\'') {
                        chars.next();
                    } else {
                        closed = Some(n);
                        break;
                    }
                }
            }

            match closed {
                Some(n) => {
                    raw.push_str(&current[..n]);
                    let after = current[n + 1..].trim_start();
                    if !after.is_empty() && !after.starts_with('#') {
                        return Err(ParseError::new(line, lines[line], "Unexpected characters near the end of a quoted scalar"));
                    }
                    break;
                }
                None => {
                    raw.push_str(current);
                    raw.push('\n');
                    line += 1;
                    if line >= lines.len() {
                        return Err(ParseError::new(at, lines[at], "Malformed inline YAML string"));
                    }
                    current = lines[line];
                }
            }
        }

        let folded = fold_quoted(&raw);
        let text = if quote == '"' { unescape(&folded) } else { folded.replace("''", "'") };

        Ok((Value::String(text), line + 1))
    }

    /// Folds the line breaks of a multi-line quoted scalar: one break becomes a space, and each
    /// further blank line a newline.
    fn fold_quoted(raw: &str) -> String {
        let parts: Vec<&str> = raw.split('\n').collect();
        if parts.len() == 1 {
            return raw.to_string();
        }

        let mut text = String::new();
        let mut pending_breaks = 0;
        for (n, part) in parts.iter().enumerate() {
            let mut part = if n == 0 { *part } else { part.trim_start_matches([' ', '\t']) };
            if n + 1 < parts.len() {
                part = part.trim_end_matches([' ', '\t']);
            }
            if n > 0 && part.is_empty() && n + 1 < parts.len() {
                pending_breaks += 1;
                continue;
            }
            if n > 0 {
                if pending_breaks > 0 {
                    text.push_str(&"\n".repeat(pending_breaks));
                } else {
                    text.push(' ');
                }
                pending_breaks = 0;
            }
            text.push_str(part);
        }
        text
    }

    fn unescape(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('0') => out.push('\0'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        }
        out
    }

    fn block(lines: &[&str], at: usize, header: &str, style: char, end: usize) -> Result<(Value, usize), ParseError> {
        let mut chomping = None;
        let mut header = header;
        while let Some(c) = header.chars().next() {
            match c {
                '+' | '-' => chomping = Some(c),
                '1'..='9' => {}
                _ => break,
            }
            header = &header[1..];
        }
        let header = header.trim_start();
        if !header.is_empty() && !header.starts_with('#') {
            return Err(ParseError::new(at, lines[at], "Unable to parse"));
        }

        let body = &lines[at + 1..end];
        let width = body.iter().find(|l| !blank(l)).map_or(0, |l| indent(l));
        let content: Vec<&str> = body.iter().map(|l| if blank(l) { "" } else { &l[width.min(indent(l))..] }).collect();

        let mut text = String::new();
        if style == '|' {
            text = content.join("\n");
        } else {
            let mut breaks = 0;
            for (n, line) in content.iter().enumerate() {
                if line.is_empty() {
                    breaks += 1;
                    continue;
                }
                if n > 0 && !text.is_empty() {
                    text.push_str(&if breaks > 0 { "\n".repeat(breaks) } else { " ".to_string() });
                }
                breaks = 0;
                text.push_str(line);
            }
        }

        let text = text.trim_end_matches('\n').to_string();
        let text = match chomping {
            Some('-') => text,
            _ if text.is_empty() => text,
            _ => text + "\n",
        };

        Ok((Value::String(text), end))
    }

    fn plain(lines: &[&str], at: usize, rest: &str, end: usize) -> Result<(Value, usize), ParseError> {
        let mut parts = vec![without_comment(rest).trim_end()];
        for line in &lines[at + 1..end] {
            let line = line.trim();
            if line.starts_with('#') {
                break;
            }
            parts.push(without_comment(line).trim_end());
        }

        for (n, part) in parts.iter().enumerate() {
            if part.contains(": ") || part.ends_with(':') {
                return Err(ParseError::new(at + n, lines[at + n], "A colon cannot be used in an unquoted mapping value"));
            }
        }

        if parts.len() == 1 {
            let text = parts[0];
            let lower = text.to_ascii_lowercase();
            return Ok((
                match lower.as_str() {
                    "" | "~" | "null" => Value::Null,
                    "true" | "false" => Value::Scalar(text.to_string()),
                    _ if text.parse::<f64>().is_ok() => Value::Scalar(text.to_string()),
                    _ => Value::String(text.to_string()),
                },
                end,
            ));
        }

        let mut text = String::new();
        let mut breaks = 0;
        for (n, part) in parts.iter().enumerate() {
            if part.is_empty() {
                breaks += 1;
                continue;
            }
            if n > 0 {
                text.push_str(&if breaks > 0 { "\n".repeat(breaks) } else { " ".to_string() });
            }
            breaks = 0;
            text.push_str(part);
        }

        Ok((Value::String(text), end))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn parsed(source: &str) -> IndexMap<String, Value> {
            parse(source).unwrap_or_else(|e| panic!("{}", e.message))
        }

        #[test]
        fn reads_the_scalar_styles() {
            let values = parsed("a: plain # comment\nb: \"Spans\n  two lines.\"\nc: 'The team''s.'\nd: > # c\n  Folded\n  text.\n\n  More.\ne: 12\nf:\n  - x");
            assert_eq!(values["a"], Value::String("plain".into()));
            assert_eq!(values["b"], Value::String("Spans two lines.".into()));
            assert_eq!(values["c"], Value::String("The team's.".into()));
            assert_eq!(values["d"], Value::String("Folded text.\nMore.\n".into()));
            assert_eq!(values["e"], Value::Scalar("12".into()));
            assert_eq!(values["f"], Value::Other);
        }

        #[test]
        fn rejects_a_colon_in_a_plain_scalar() {
            assert!(parse("a: Use when: now.").is_err());
            assert!(parse("a: http://example.com").is_ok());
        }
    }
}
