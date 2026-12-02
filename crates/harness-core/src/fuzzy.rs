//! Shared fuzzy matching primitives for composer completion sources.

use std::{cmp::Reverse, ops::Range};

use nucleo_matcher::{
    Config, Matcher, Utf32Str,
    pattern::{Atom, AtomKind, CaseMatching, Normalization},
};

pub(crate) fn matches(
    texts: &[&str],
    query: &str,
    limit: usize,
) -> Vec<(usize, Vec<Range<usize>>)> {
    let atom = Atom::new(
        query,
        CaseMatching::Smart,
        Normalization::Smart,
        AtomKind::Fuzzy,
        false,
    );
    let mut matcher = Matcher::new(Config::DEFAULT.match_paths());
    let mut chars = Vec::new();
    let mut scored: Vec<(u16, usize)> = texts
        .iter()
        .enumerate()
        .filter_map(|(index, text)| {
            atom.score(haystack(text, &mut chars), &mut matcher)
                .map(|score| (score, index))
        })
        .collect();
    scored.sort_by_key(|&(score, index)| {
        (
            Reverse(score),
            texts.get(index).map_or(usize::MAX, |text| text.len()),
            texts.get(index).copied().unwrap_or_default(),
        )
    });
    scored.truncate(limit);

    let mut indices = Vec::new();
    scored
        .into_iter()
        .filter_map(|(_, index)| {
            let text = texts.get(index)?;
            indices.clear();
            atom.indices(haystack(text, &mut chars), &mut matcher, &mut indices);
            Some((index, byte_ranges(text, &mut indices)))
        })
        .collect()
}

fn haystack<'a>(text: &'a str, chars: &'a mut Vec<char>) -> Utf32Str<'a> {
    if text.is_ascii() {
        Utf32Str::Ascii(text.as_bytes())
    } else {
        chars.clear();
        chars.extend(text.chars());
        Utf32Str::Unicode(chars)
    }
}

fn byte_ranges(text: &str, indices: &mut [u32]) -> Vec<Range<usize>> {
    indices.sort_unstable();
    let mut wanted = indices.iter().peekable();
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for (char_index, (start, ch)) in text.char_indices().enumerate() {
        let Some(&&next) = wanted.peek() else { break };
        if usize::try_from(next).ok() != Some(char_index) {
            continue;
        }
        while wanted.next_if_eq(&&next).is_some() {}
        let end = start + ch.len_utf8();
        match ranges.last_mut() {
            Some(last) if last.end == start => last.end = end,
            Some(_) | None => ranges.push(start..end),
        }
    }
    ranges
}
