//! A repeat whose body can match nothing, with and without
//! `RegexBuilder::empty_turn_ends_repeat`. Every expected span here was
//! measured with CPython 3.13's `re.search`, which ends a repeat at the first
//! turn that takes no character, as Perl and PCRE do.

use fancy_regex::RegexBuilder;

/// The span of every group of the first match, `None` for one that did not
/// take part.
fn spans(
    pattern: &str,
    haystack: &str,
    empty_turn_ends_repeat: bool,
) -> Vec<Option<(usize, usize)>> {
    let regex = RegexBuilder::new(pattern)
        .empty_turn_ends_repeat(empty_turn_ends_repeat)
        .build()
        .unwrap();
    let captures = regex.captures(haystack).unwrap().unwrap();
    (0..captures.len())
        .map(|i| captures.get(i).map(|m| (m.start(), m.end())))
        .collect()
}

fn python(pattern: &str, haystack: &str) -> Vec<Option<(usize, usize)>> {
    spans(pattern, haystack, true)
}

#[test]
fn the_group_holds_the_empty_turn_that_ended_the_repeat() {
    assert_eq!(python("([^a]*)+", "b"), [Some((0, 1)), Some((1, 1))]);
    assert_eq!(python("([^a]*)*", "b"), [Some((0, 1)), Some((1, 1))]);
}

#[test]
fn no_other_way_through_the_body_is_tried_after_an_empty_turn() {
    assert_eq!(python("(?:a||b)+", "ab"), [Some((0, 1))]);
}

#[test]
fn a_bounded_repeat_ends_at_an_empty_turn_too() {
    assert_eq!(
        python("(b||[ab]){0,2}[^a]", "aba"),
        [Some((0, 2)), Some((1, 1))]
    );
}

#[test]
fn nested_repeats_each_end_at_their_own_empty_turn() {
    assert_eq!(
        python("(?:(([^a]|[^a])*)*)*", "cb"),
        [Some((0, 2)), Some((2, 2)), Some((1, 2))]
    );
}

#[test]
fn an_inner_repeat_entered_again_does_not_read_the_last_entry_s_turn() {
    // Each entry of the inner `{2,}` starts afresh; reading where the previous
    // entry's last turn began ended it early, with an empty match.
    assert_eq!(
        python("(?:(a|\\b){2,}){2,}", "ac"),
        [Some((0, 1)), Some((0, 1))]
    );
    assert_eq!(
        spans("(?:(a|\\b){2,}){2,}", "ac", false),
        [Some((0, 1)), Some((0, 1))]
    );
}

#[test]
fn a_body_that_always_takes_a_character_is_unchanged() {
    assert_eq!(python("(x+)+", "xx"), [Some((0, 2)), Some((0, 2))]);
    assert_eq!(spans("(x+)+", "xx", false), [Some((0, 2)), Some((0, 2))]);
}

#[test]
fn without_the_option_the_group_keeps_the_turn_before_the_empty_one() {
    assert_eq!(spans("([^a]*)+", "b", false), [Some((0, 1)), Some((0, 1))]);
    assert_eq!(spans("(?:a||b)+", "ab", false), [Some((0, 2))]);
}

#[test]
fn a_lazy_repeat_inside_a_loop_is_not_folded_away() {
    // `(b+?)*` is not `(b+?)?`: each lazy turn takes one `b` and the loop
    // takes the rest. This holds with or without the option.
    for on in [false, true] {
        assert_eq!(spans("((?:b)+?)*", "bbc", on), [Some((0, 2)), Some((1, 2))]);
        assert_eq!(spans("(?:b+?)*", "bb", on), [Some((0, 2))]);
    }
}
