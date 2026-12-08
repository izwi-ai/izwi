//! Word times from the two heads' outputs: host arithmetic only.
//!
//! 1. The transcript's words get CTC labels (the tokenizer's word splitter)
//!    and are force-aligned on the CTC head's frames, one frame per 80 ms. When the frames are too few for the labels, each frame is
//!    split in two.
//! 2. The boundary head scores a word start and a word end at every 10 ms
//!    mel frame. A dynamic program moves each word's start and end near
//!    its CTC time to where those scores are highest, keeping the words in
//!    order and each at least a minimum length. When no placement is
//!    feasible the CTC times stand.

use crate::error::{Error, Result};

/// A word with its start and end in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// The word times of one piece.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct WordTimes {
    /// The times after boundary placement (the CTC times when it is
    /// infeasible).
    pub(crate) words: Vec<TimedWord>,
    /// The CTC head's times alone.
    pub(crate) ctc_words: Vec<TimedWord>,
    /// Why the words are untimed or kept their CTC times, if they did.
    pub(crate) note: Option<String>,
}

/// The frame-by-frame CTC alignment of `targets` (class indices into each
/// frame's `classes` log-probabilities) with the most probable path:
/// per frame, the class it emits. `log_probs` is row-major `[frames,
/// classes]`.
///
/// The recurrence, its 32-bit arithmetic and its tie-breaking (stay, then
/// advance one, then skip a blank, each only when strictly better) are the
/// reference aligner's, so equal inputs give equal paths.
pub(crate) fn ctc_forced_align(
    log_probs: &[f32],
    classes: usize,
    targets: &[usize],
    blank: usize,
) -> Result<Vec<usize>> {
    let fail = |message: String| Err(Error::InferenceError(message));
    if classes == 0 || !log_probs.len().is_multiple_of(classes) {
        return fail("CTC alignment got a ragged log-probability matrix".into());
    }
    let frames = log_probs.len() / classes;
    let labels = targets.len();
    if labels == 0 || frames == 0 {
        return fail("CTC alignment needs frames and labels".into());
    }
    if blank >= classes
        || targets
            .iter()
            .any(|target| *target >= classes || *target == blank)
    {
        return fail("CTC alignment got a label outside its classes".into());
    }
    let repeats = targets.windows(2).filter(|pair| pair[0] == pair[1]).count();
    if frames < labels + repeats {
        return fail(format!(
            "{frames} frames are too few for {labels} CTC labels with {repeats} adjacent repeats"
        ));
    }
    let states = 2 * labels + 1;
    let class_of = |state: usize| {
        if state.is_multiple_of(2) {
            blank
        } else {
            targets[state / 2]
        }
    };
    let mut previous = vec![f32::NEG_INFINITY; states];
    let mut current = vec![f32::NEG_INFINITY; states];
    let mut back = vec![0_u8; frames * states];
    previous[0] = log_probs[blank];
    previous[1] = log_probs[targets[0]];
    for frame in 1..frames {
        let row = &log_probs[frame * classes..(frame + 1) * classes];
        current[0] = previous[0] + row[blank];
        for state in 1..states {
            let stay = previous[state];
            let advance = previous[state - 1];
            let skip =
                if state % 2 == 1 && state != 1 && targets[state / 2] != targets[state / 2 - 1] {
                    previous[state - 2]
                } else {
                    f32::NEG_INFINITY
                };
            let (best, step) = if skip > advance && skip > stay {
                (skip, 2)
            } else if advance > stay && advance > skip {
                (advance, 1)
            } else {
                (stay, 0)
            };
            current[state] = best + row[class_of(state)];
            back[frame * states + state] = step;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let mut state = if previous[states - 1] > previous[states - 2] {
        states - 1
    } else {
        states - 2
    };
    if previous[state] == f32::NEG_INFINITY {
        return fail("CTC alignment found no path".into());
    }
    let mut path = vec![blank; frames];
    for frame in (0..frames).rev() {
        path[frame] = class_of(state);
        state -= usize::from(back[frame * states + state]);
    }
    Ok(path)
}

/// The `[start, end)` frame span of each label of an aligned path: one per
/// run of a non-blank class.
pub(crate) fn merge_label_spans(path: &[usize], blank: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    for frame in 1..=path.len() {
        if frame == path.len() || path[frame] != path[start] {
            if path[start] != blank {
                spans.push((start, frame));
            }
            start = frame;
        }
    }
    spans
}

/// Places every word's start and end: `start_1 < end_1 <= start_2 < ...`,
/// each word at least `min_duration` positions long and each boundary within
/// `window` of its anchor, maximising the boundary scores less `penalty` per
/// position away from the anchors. `None` when no placement satisfies the
/// constraints. Among equal placements the later positions win, as in the
/// reference.
pub(crate) fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let positions = start_scores.len().min(end_scores.len());
    if positions == 0 {
        return None;
    }
    const UNREACHABLE: f64 = -1e18;
    // Per boundary: its first position and, per position of its window, the
    // best earlier position of the boundary before it.
    let mut back: Vec<(usize, Vec<usize>)> = Vec::with_capacity(2 * anchors.len());
    let mut previous: Option<(usize, Vec<f64>, Vec<f64>, Vec<usize>)> = None;
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary.is_multiple_of(2) {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = (anchor - window).floor().max(0.0);
        let high = (anchor + window).ceil().min((positions - 1) as f64);
        if low > high {
            return None;
        }
        let (low, high) = (low as usize, high as usize);
        let scores = if boundary.is_multiple_of(2) {
            start_scores
        } else {
            end_scores
        };
        let own = (low..=high)
            .map(|position| scores[position] - penalty * (position as f64 - anchor).abs());
        let (values, pointers): (Vec<f64>, Vec<usize>) = match &previous {
            None => (own.collect(), Vec::new()),
            Some((previous_low, previous_values, best, best_index)) => {
                // An end comes at least `min_duration` after its start; a
                // start no earlier than the end before it.
                let gap = if boundary % 2 == 1 { min_duration } else { 0 };
                let last = previous_low + previous_values.len() - 1;
                own.zip(low..=high)
                    .map(|(score, position)| {
                        let reach = position.checked_sub(gap).map(|latest| latest.min(last));
                        match reach.and_then(|latest| latest.checked_sub(*previous_low)) {
                            Some(latest) if best[latest] > UNREACHABLE / 2.0 => {
                                (score + best[latest], best_index[latest])
                            }
                            _ => (UNREACHABLE, 0),
                        }
                    })
                    .unzip()
            }
        };
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        // Running maximum, and among equal maxima the latest position.
        let mut best = Vec::with_capacity(values.len());
        let mut best_index = Vec::with_capacity(values.len());
        let (mut top, mut top_index) = (f64::NEG_INFINITY, 0);
        for (index, value) in values.iter().copied().enumerate() {
            if value >= top {
                top = value;
                top_index = index;
            }
            best.push(top);
            best_index.push(top_index);
        }
        back.push((previous.as_ref().map_or(0, |entry| entry.0), pointers));
        previous = Some((low, values, best, best_index));
    }
    let (mut window_start, values, _, _) = previous?;
    // The first maximum, as `argmax` picks it.
    let mut index = 0;
    for (candidate, value) in values.iter().enumerate() {
        if *value > values[index] {
            index = candidate;
        }
    }
    let mut path = vec![window_start + index];
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, pointers) = &back[boundary];
        index = pointers[index];
        window_start = *start;
        path.push(window_start + index);
    }
    path.reverse();
    Some(path.chunks(2).map(|pair| (pair[0], pair[1])).collect())
}

/// `ln(sigmoid(x))`, stable for large `|x|`.
pub(crate) fn log_sigmoid(x: f64) -> f64 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

/// Whether `char` is a Chinese character or Japanese kana.
fn is_chinese_or_japanese_char(char: char) -> bool {
    matches!(
        u32::from(char),
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
    )
}

/// Whether most letters of `text` are Chinese characters or kana: the guess
/// for a detected language, which the model does not report.
pub(crate) fn is_chinese_or_japanese_script(text: &str) -> bool {
    let letters = text.chars().filter(|char| char.is_alphabetic());
    let (mut all, mut matching) = (0usize, 0usize);
    for letter in letters {
        all += 1;
        matching += usize::from(is_chinese_or_japanese_char(letter));
    }
    2 * matching > all
}

/// Case folding for label lookup: lowercase, with the foldings lowercase
/// leaves alone in the model's languages (`ß` to `ss`, final sigma to
/// sigma, long s to s).
pub(crate) fn case_fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for char in text.chars().flat_map(char::to_lowercase) {
        match char {
            'ß' => folded.push_str("ss"),
            'ς' => folded.push('σ'),
            'ſ' => folded.push('s'),
            other => folded.push(other),
        }
    }
    folded
}

/// What [`time_words`] reads: one piece's head outputs on the host.
pub(crate) struct AlignmentInputs<'a> {
    /// Each word with its CTC classes as indices into the columns of
    /// `ctc_log_probs` (none for a word of punctuation only).
    pub(crate) words: &'a [(String, Vec<usize>)],
    /// Row-major `[ctc_frames, classes]`; the blank is the last column.
    pub(crate) ctc_log_probs: &'a [f32],
    pub(crate) classes: usize,
    /// The boundary head's `[start, end]` logits per mel frame, when the
    /// times are to be refined.
    pub(crate) boundary_logits: Option<&'a [[f32; 2]]>,
    /// Valid mel frames of the piece.
    pub(crate) mel_frames: usize,
    /// Mel frames per CTC frame.
    pub(crate) subsampling: usize,
    /// Seconds per mel frame.
    pub(crate) hop_seconds: f64,
    pub(crate) window_frames: usize,
    pub(crate) penalty: f64,
    pub(crate) min_duration_frames: usize,
}

/// Times, to whole mel frames; rounding only removes float noise.
fn seconds(frame: usize, hop_seconds: f64) -> f64 {
    (frame as f64 * hop_seconds * 100.0).round() / 100.0
}

/// The word times of one piece.
pub(crate) fn time_words(inputs: &AlignmentInputs<'_>) -> Result<WordTimes> {
    let blank = inputs.classes.saturating_sub(1);
    let labels = inputs
        .words
        .iter()
        .flat_map(|(_, labels)| labels.iter().copied())
        .collect::<Vec<_>>();
    if labels.is_empty() {
        return Ok(WordTimes::default());
    }
    let frames = inputs.ctc_log_probs.len() / inputs.classes.max(1);
    let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
    // A frame per label and one between repeated labels; for faster speech
    // each frame is split in two.
    let Some(split) = [1usize, 2]
        .into_iter()
        .find(|parts| frames * parts >= labels.len() + repeats)
    else {
        return Ok(WordTimes {
            note: Some(format!(
                "{frames} frames are too few for {} CTC labels with {repeats} adjacent repeats, even with each frame split in two",
                labels.len()
            )),
            ..WordTimes::default()
        });
    };
    let path = if split == 1 {
        ctc_forced_align(inputs.ctc_log_probs, inputs.classes, &labels, blank)?
    } else {
        let mut doubled = Vec::with_capacity(inputs.ctc_log_probs.len() * split);
        for row in inputs.ctc_log_probs.chunks(inputs.classes) {
            for _ in 0..split {
                doubled.extend_from_slice(row);
            }
        }
        ctc_forced_align(&doubled, inputs.classes, &labels, blank)?
    };
    let step = inputs.subsampling / split;
    let mut spans = merge_label_spans(&path, blank)
        .into_iter()
        .map(|(start, end)| (start * step, end * step));
    // Each timed word's first mel frame and its end.
    let mut word_spans = Vec::new();
    for (word, word_labels) in inputs.words {
        let mut first = None;
        let mut last = None;
        for _ in word_labels {
            let span = spans.next().ok_or_else(|| {
                Error::InferenceError("CTC alignment lost a label of the transcript".into())
            })?;
            first.get_or_insert(span.0);
            last = Some(span.1);
        }
        if let (Some(start), Some(end)) = (first, last) {
            word_spans.push((word.clone(), start, end));
        }
    }
    let hop = inputs.hop_seconds;
    // The head's last frame can pass the end of the audio.
    let ctc_words = word_spans
        .iter()
        .map(|(word, start, end)| TimedWord {
            word: word.clone(),
            start: seconds(*start, hop),
            end: seconds((*end).min(inputs.mel_frames), hop),
        })
        .collect::<Vec<_>>();
    let Some(logits) = inputs.boundary_logits else {
        return Ok(WordTimes {
            words: ctc_words.clone(),
            ctc_words,
            note: None,
        });
    };
    let logits = &logits[..inputs.mel_frames.min(logits.len())];
    // A repeated last position is where the last word can end.
    let score = |column: usize| -> Vec<f64> {
        let mut scores = logits
            .iter()
            .map(|frame| log_sigmoid(f64::from(frame[column])))
            .collect::<Vec<_>>();
        if let Some(last) = scores.last().copied() {
            scores.push(last);
        }
        scores
    };
    let anchors = word_spans
        .iter()
        .map(|(_, start, end)| (*start as f64, *end as f64))
        .collect::<Vec<_>>();
    match place_word_boundaries(
        &score(0),
        &score(1),
        &anchors,
        inputs.window_frames as f64,
        inputs.penalty,
        inputs.min_duration_frames,
    ) {
        Some(boundaries) => Ok(WordTimes {
            words: word_spans
                .iter()
                .zip(boundaries)
                .map(|((word, _, _), (start, end))| TimedWord {
                    word: word.clone(),
                    start: seconds(start, hop),
                    end: seconds(end, hop),
                })
                .collect(),
            ctc_words,
            note: None,
        }),
        None => Ok(WordTimes {
            words: ctc_words.clone(),
            ctc_words,
            note: Some(format!(
                "no word boundary placement fits {} words in {} frames; the words keep the CTC times",
                word_spans.len(),
                inputs.mel_frames
            )),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Log-probabilities that put `peak` on one class per frame.
    fn peaked(path: &[usize], classes: usize) -> Vec<f32> {
        let mut log_probs = Vec::new();
        for class in path {
            for other in 0..classes {
                log_probs.push(if other == *class { -0.1 } else { -5.0 });
            }
        }
        log_probs
    }

    #[test]
    fn the_alignment_follows_the_frames_and_separates_repeats() {
        // Classes 0 and 1, blank 2.
        let frames = [2, 0, 0, 2, 1, 1, 2];
        let path = ctc_forced_align(&peaked(&frames, 3), 3, &[0, 1], 2).unwrap();
        assert_eq!(path, frames);
        assert_eq!(merge_label_spans(&path, 2), vec![(1, 3), (4, 6)]);

        // A repeated label needs a blank between its two spans.
        let path = ctc_forced_align(&peaked(&[0, 0, 0, 0], 2), 2, &[0, 0], 1).unwrap();
        let spans = merge_label_spans(&path, 1);
        assert_eq!(spans.len(), 2);
        assert!(spans[0].1 < spans[1].0);

        // Exactly as many frames as labels: no blank fits.
        let path = ctc_forced_align(&peaked(&[2, 2], 3), 3, &[0, 1], 2).unwrap();
        assert_eq!(path, [0, 1]);
        assert!(ctc_forced_align(&peaked(&[0], 3), 3, &[0, 1], 2).is_err());
        assert!(ctc_forced_align(&peaked(&[0, 0], 2), 2, &[0, 0], 1).is_err());
    }

    /// Every placement by exhaustive search, for small cases.
    fn brute_force(
        start: &[f64],
        end: &[f64],
        anchors: &[(f64, f64)],
        window: f64,
        penalty: f64,
        min_duration: usize,
    ) -> Option<f64> {
        fn walk(
            boundary: usize,
            floor: usize,
            total: f64,
            best: &mut Option<f64>,
            context: &(&[f64], &[f64], &[(f64, f64)], f64, f64, usize),
        ) {
            let (start, end, anchors, window, penalty, min_duration) = *context;
            if boundary == 2 * anchors.len() {
                if best.is_none_or(|top| total > top) {
                    *best = Some(total);
                }
                return;
            }
            let (anchor, scores) = if boundary.is_multiple_of(2) {
                (anchors[boundary / 2].0, start)
            } else {
                (anchors[boundary / 2].1, end)
            };
            for position in floor..scores.len() {
                let distance = (position as f64 - anchor).abs();
                if distance > window {
                    continue;
                }
                let next_floor = if boundary.is_multiple_of(2) {
                    position + min_duration
                } else {
                    position
                };
                walk(
                    boundary + 1,
                    next_floor,
                    total + scores[position] - penalty * distance,
                    best,
                    context,
                );
            }
        }
        let mut best = None;
        walk(
            0,
            0,
            0.0,
            &mut best,
            &(start, end, anchors, window, penalty, min_duration),
        );
        best
    }

    #[test]
    fn boundary_placement_is_optimal_and_ordered() {
        // A small deterministic pseudo-random score table.
        let mut seed = 0x2545_f491_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            -((seed % 1000) as f64) / 250.0
        };
        for case in 0..40 {
            let positions = 14 + case % 5;
            let start = (0..positions).map(|_| next()).collect::<Vec<_>>();
            let end = (0..positions).map(|_| next()).collect::<Vec<_>>();
            let anchors = [(1.0, 4.0), (5.0, 8.0), (8.0, 12.0)];
            let (window, penalty, min_duration) = (3.0, 0.05, 2);
            let placed =
                place_word_boundaries(&start, &end, &anchors, window, penalty, min_duration)
                    .unwrap();
            let mut total = 0.0;
            let mut floor = 0;
            for ((word_start, word_end), (anchor_start, anchor_end)) in placed.iter().zip(anchors) {
                assert!(*word_start >= floor && word_end - word_start >= min_duration);
                floor = *word_end;
                total += start[*word_start] - penalty * (*word_start as f64 - anchor_start).abs();
                total += end[*word_end] - penalty * (*word_end as f64 - anchor_end).abs();
            }
            let best = brute_force(&start, &end, &anchors, window, penalty, min_duration).unwrap();
            assert!(
                (total - best).abs() < 1e-9,
                "case {case}: {total} vs {best}"
            );
        }
    }

    #[test]
    fn an_infeasible_placement_is_reported() {
        let scores = vec![0.0; 6];
        // Two words of at least four positions each do not fit six.
        let anchors = [(0.0, 2.0), (2.0, 4.0)];
        assert!(place_word_boundaries(&scores, &scores, &anchors, 1.0, 0.05, 4).is_none());
        assert_eq!(
            place_word_boundaries(&scores, &scores, &[], 1.0, 0.05, 4),
            Some(Vec::new())
        );
    }

    #[test]
    fn words_are_timed_from_the_ctc_path_and_refined_by_the_boundary_scores() {
        // Two words: labels [0] and [1, 0]; blank is class 2. Eight mel
        // frames per CTC frame, 10 ms each.
        let frames = [2, 0, 2, 1, 0, 2];
        let log_probs = peaked(&frames, 3);
        let words = vec![
            ("Hi,".to_string(), vec![0]),
            ("!".to_string(), vec![]),
            ("there".to_string(), vec![1, 0]),
        ];
        let mel_frames = 44;
        let mut boundary = vec![[-6.0_f32, -6.0]; mel_frames];
        boundary[10][0] = 6.0; // first word starts at 0.10 s
        boundary[17][1] = 6.0; // and ends at 0.17 s
        boundary[22][0] = 6.0;
        boundary[41][1] = 6.0;
        let mut inputs = AlignmentInputs {
            words: &words,
            ctc_log_probs: &log_probs,
            classes: 3,
            boundary_logits: None,
            mel_frames,
            subsampling: 8,
            hop_seconds: 0.01,
            window_frames: 48,
            penalty: 0.05,
            min_duration_frames: 6,
        };
        let ctc = time_words(&inputs).unwrap();
        let word = |word: &str, start, end| TimedWord {
            word: word.to_string(),
            start,
            end,
        };
        assert_eq!(
            ctc.ctc_words,
            vec![word("Hi,", 0.08, 0.16), word("there", 0.24, 0.4)]
        );
        assert_eq!(ctc.words, ctc.ctc_words);

        inputs.boundary_logits = Some(&boundary);
        let refined = time_words(&inputs).unwrap();
        assert_eq!(refined.ctc_words, ctc.ctc_words);
        assert_eq!(
            refined.words,
            vec![word("Hi,", 0.1, 0.17), word("there", 0.22, 0.41)]
        );
        assert_eq!(refined.note, None);
    }

    #[test]
    fn fast_speech_splits_each_frame_in_two() {
        // Three labels on two frames only fit with the frames split.
        let log_probs = peaked(&[0, 1], 4);
        let words = vec![("abc".to_string(), vec![0, 1, 2])];
        let inputs = AlignmentInputs {
            words: &words,
            ctc_log_probs: &log_probs,
            classes: 4,
            boundary_logits: None,
            mel_frames: 16,
            subsampling: 8,
            hop_seconds: 0.01,
            window_frames: 48,
            penalty: 0.05,
            min_duration_frames: 6,
        };
        let timed = time_words(&inputs).unwrap();
        assert_eq!(timed.words.len(), 1);
        assert_eq!((timed.words[0].start, timed.words[0].end), (0.0, 0.16));

        // Five labels cannot fit two frames even split.
        let words = vec![("abcde".to_string(), vec![0, 1, 2, 0, 1])];
        let timed = time_words(&AlignmentInputs {
            words: &words,
            ..inputs
        })
        .unwrap();
        assert!(timed.words.is_empty() && timed.note.is_some());
    }

    #[test]
    fn script_and_case_helpers() {
        assert!(is_chinese_or_japanese_script("二十九岁的Mala医生"));
        assert!(is_chinese_or_japanese_script("こんにちは、世界"));
        assert!(!is_chinese_or_japanese_script("Hello 世界 and more words"));
        assert_eq!(case_fold("Straße ΟΔΟΣ"), "strasse οδοσ");
        assert!((log_sigmoid(0.0) - 0.5_f64.ln()).abs() < 1e-12);
        assert!(log_sigmoid(-800.0).is_finite() && log_sigmoid(800.0) <= 0.0);
    }
}
