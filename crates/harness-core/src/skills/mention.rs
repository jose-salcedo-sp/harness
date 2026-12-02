//! Finding `/query` tokens and complete selected skill tokens.

use std::ops::Range;

use super::SkillName;
use crate::files::MentionEdit;

/// A `/query` token under the composer's cursor.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SkillMention {
    range: Range<usize>,
    query: String,
    append_space: bool,
}

impl SkillMention {
    /// Finds the `/query` token around byte offset `cursor`.
    ///
    /// `/` must begin a whitespace-delimited token, which avoids treating
    /// paths and prose containing slashes as skill invocations.
    pub fn at_cursor(text: &str, cursor: usize) -> Option<Self> {
        let before = text.get(..cursor)?;
        let after = text.get(cursor..)?;
        let start = before
            .char_indices()
            .rev()
            .find(|(_, ch)| ch.is_whitespace())
            .map_or(0, |(ix, ch)| ix + ch.len_utf8());
        let query = before.get(start..)?.strip_prefix('/')?;
        if query.contains('/') {
            return None;
        }
        let (end, append_space) = after
            .find(char::is_whitespace)
            .map_or((text.len(), true), |len| (cursor + len, false));
        Some(Self {
            range: start..end,
            query: query.to_owned(),
            append_space,
        })
    }

    /// The text between `/` and the cursor.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Byte offset of the token's `/`.
    pub fn start(&self) -> usize {
        self.range.start
    }

    /// Replaces the query token with a complete `/name` invocation.
    pub fn accept(&self, name: &SkillName) -> MentionEdit {
        let mut text = format!("/{name}");
        if self.append_space {
            text.push(' ');
        }
        MentionEdit {
            range: self.range.clone(),
            text,
        }
    }
}

/// A complete `/name` token found in submitted text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SkillToken {
    /// Byte range including `/`.
    pub range: Range<usize>,
    /// Name without `/`.
    pub name: SkillName,
}

impl SkillToken {
    /// Finds complete valid skill tokens in `text`.
    pub fn parse(text: &str) -> Vec<Self> {
        token_ranges(text)
            .filter_map(|range| {
                let token = text.get(range.clone())?;
                let name = SkillName::new(token.strip_prefix('/')?).ok()?;
                Some(Self { range, name })
            })
            .collect()
    }
}

fn token_ranges(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut offset = 0;
    text.split_inclusive(char::is_whitespace)
        .filter_map(move |piece| {
            let trimmed = piece.trim_end_matches(char::is_whitespace);
            let start = offset;
            offset += piece.len();
            (!trimmed.is_empty()).then_some(start..start + trimmed.len())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_end(text: &str) -> Option<SkillMention> {
        SkillMention::at_cursor(text, text.len())
    }

    #[test]
    fn bare_slash_opens_with_empty_query() {
        assert_eq!(at_end("/").unwrap().query(), "");
    }

    #[test]
    fn parses_token_after_whitespace() {
        let mention = at_end("please /rev").unwrap();
        assert_eq!(mention.query(), "rev");
        assert_eq!(mention.start(), 7);
    }

    #[test]
    fn rejects_slash_inside_words_and_paths() {
        assert_eq!(at_end("path/to"), None);
        assert_eq!(at_end("/one/two"), None);
    }

    #[test]
    fn cursor_query_and_replacement_cover_whole_token() {
        let mention = SkillMention::at_cursor("/review rest", 4).unwrap();
        let name = SkillName::new("review-code").unwrap();
        assert_eq!(
            mention.accept(&name),
            MentionEdit {
                range: 0..7,
                text: "/review-code".to_owned()
            }
        );
    }

    #[test]
    fn token_parser_finds_only_whitespace_delimited_invocations() {
        let tokens = SkillToken::parse("use /review and path/to plus /explain\n/review");
        let names: Vec<_> = tokens.iter().map(|token| token.name.as_str()).collect();
        assert_eq!(names, ["review", "explain", "review"]);
        assert_eq!(&"use /review"[tokens[0].range.clone()], "/review");
    }
}
