//! An upload whose decode is under way.
//!
//! A long file takes a second or more to decode, and the model can start on
//! its first chunks long before the last ones exist. The decode publishes the
//! beginning of the file as it is produced ([`DecodeProgress::append`]); a
//! transcription follows it ([`DecodingAudio::wait_for_more`]) and gets the
//! whole at the end. Only the whole is authoritative: a decode may start over
//! with another decoder, or fail after most of the file.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::canonical_sample;
use crate::error::{Error, Result};

/// Samples published at a time, at least: 30 s of canonical speech, one
/// chunk.
pub(super) const MIN_PUBLISHED_SAMPLES: usize = 30 * super::CANONICAL_SPEECH_SAMPLE_RATE as usize;

/// The beginning of a file that is published while it is decoded, half an
/// hour (115 MB) unless the reader asks for more
/// ([`DecodingAudio::publish_up_to`]).
const MAX_PUBLISHED_SAMPLES: usize = 30 * 60 * super::CANONICAL_SPEECH_SAMPLE_RATE as usize;

/// What a reader with a CUDA device asks for, two hours (461 MB). An L40S
/// transcribes audio at 900 times real time, not far behind the decode's
/// 1,200, so it ran out of the first half hour of a longer file and waited.
/// It is busy with two hours for longer than the rest of a four-hour file
/// takes to decode.
pub(crate) const MAX_PUBLISHED_SAMPLES_ON_CUDA: usize = 4 * MAX_PUBLISHED_SAMPLES;

#[derive(Debug)]
struct Progress {
    /// Samples that are published at most.
    limit: usize,
    /// Published samples nobody has taken yet; `taken` came before them.
    waiting: Vec<f32>,
    taken: usize,
    /// Samples the current decoder has produced.
    decoded: usize,
    whole: Option<Whole>,
}

impl Default for Progress {
    fn default() -> Self {
        Self {
            limit: MAX_PUBLISHED_SAMPLES,
            waiting: Vec::new(),
            taken: 0,
            decoded: 0,
            whole: None,
        }
    }
}

#[derive(Debug, Clone)]
struct Whole {
    /// `None` when the decode failed; whoever ran it knows why.
    samples: Option<Arc<[f32]>>,
    decode_time: Duration,
}

#[derive(Debug)]
struct Shared {
    started: Instant,
    progress: Mutex<Progress>,
    /// More samples, or the end.
    grew: Condvar,
    /// The samples decoded so far, and whether that is all of them.
    decoded: tokio::sync::watch::Sender<(usize, bool)>,
}

/// The canonical samples of an upload that is being decoded. One reader
/// follows it; any number wait for the whole.
#[derive(Debug, Clone)]
pub struct DecodingAudio {
    shared: Arc<Shared>,
}

/// Ends its decode when dropped: a decode that never finished has failed.
#[derive(Debug)]
pub struct DecodeProgress {
    audio: DecodingAudio,
}

impl From<Arc<[f32]>> for DecodingAudio {
    /// Audio whose decode is over.
    fn from(samples: Arc<[f32]>) -> Self {
        let (audio, progress) = Self::start();
        progress.finish(samples);
        audio
    }
}

impl DecodingAudio {
    /// The audio, and the handle its decode publishes through.
    pub fn start() -> (Self, DecodeProgress) {
        let audio = Self {
            shared: Arc::new(Shared {
                started: Instant::now(),
                progress: Mutex::default(),
                grew: Condvar::new(),
                decoded: tokio::sync::watch::Sender::new((0, false)),
            }),
        };
        let progress = DecodeProgress {
            audio: audio.clone(),
        };
        (audio, progress)
    }

    fn progress(&self) -> std::sync::MutexGuard<'_, Progress> {
        self.shared
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Publish the first `samples` of the file, if that is more than it
    /// would. A decode already past the old limit keeps to it.
    pub(crate) fn publish_up_to(&self, samples: usize) {
        let mut progress = self.progress();
        progress.limit = progress.limit.max(samples);
    }

    /// Append the next samples to the ones taken before, waiting for some.
    /// `false` once the decode has ended or publishes no more.
    pub(crate) fn wait_for_more(&self, samples: &mut Vec<f32>) -> bool {
        let mut progress = self.progress();
        loop {
            if progress.whole.is_some() || progress.taken >= progress.limit {
                return false;
            }
            if !progress.waiting.is_empty() {
                let more = std::mem::take(&mut progress.waiting);
                progress.taken += more.len();
                samples.extend_from_slice(&more);
                return true;
            }
            progress = self
                .shared
                .grew
                .wait(progress)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// All the samples, if the decode has ended well.
    pub(crate) fn decoded(&self) -> Option<Arc<[f32]>> {
        self.progress().whole.as_ref()?.samples.clone()
    }

    /// Whether the audio is longer than `secs`, as soon as that much of it is
    /// decoded or the decode has ended.
    pub async fn runs_past(&self, secs: f32) -> bool {
        let limit = (secs * super::CANONICAL_SPEECH_SAMPLE_RATE as f32) as usize;
        self.shared
            .decoded
            .subscribe()
            .wait_for(|(decoded, ended)| *ended || *decoded > limit)
            .await
            .is_ok_and(|decoded| decoded.0 > limit)
    }

    /// All the samples and the time their decode took, once it has ended.
    pub async fn whole(&self) -> Result<(Arc<[f32]>, Duration)> {
        // The sender lives in `shared`, so this ends only with the decode.
        let _ = self
            .shared
            .decoded
            .subscribe()
            .wait_for(|(_, ended)| *ended)
            .await;
        Self::ended_with(self.progress().whole.clone())
    }

    /// [`Self::whole`] for a blocking thread.
    pub(crate) fn wait_for_whole(&self) -> Result<(Arc<[f32]>, Duration)> {
        let mut progress = self.progress();
        while progress.whole.is_none() {
            progress = self
                .shared
                .grew
                .wait(progress)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        Self::ended_with(progress.whole.clone())
    }

    fn ended_with(whole: Option<Whole>) -> Result<(Arc<[f32]>, Duration)> {
        whole
            .and_then(|whole| whole.samples.map(|samples| (samples, whole.decode_time)))
            .ok_or_else(|| Error::InvalidInput("The audio could not be decoded".to_string()))
    }

    fn end(&self, samples: Option<Arc<[f32]>>) {
        {
            let mut progress = self.progress();
            if progress.whole.is_some() {
                return;
            }
            progress.waiting = Vec::new();
            let decoded = samples.as_ref().map_or(0, |samples| samples.len());
            self.shared.decoded.send_replace((decoded, true));
            progress.whole = Some(Whole {
                samples,
                decode_time: self.shared.started.elapsed(),
            });
        }
        self.shared.grew.notify_all();
    }
}

impl DecodeProgress {
    /// A decoder starts on the file, or starts it over.
    pub(super) fn begin(&self) {
        self.audio.progress().decoded = 0;
    }

    /// More samples in stream order. What an earlier decoder published
    /// already is not published again.
    pub(crate) fn append(&self, samples: &[f32]) {
        {
            let mut progress = self.audio.progress();
            let published = progress.taken + progress.waiting.len();
            // Samples that do not follow the published ones are not
            // published: the limit had stopped them before it was raised.
            let start = published
                .checked_sub(progress.decoded)
                .map_or(samples.len(), |start| start.min(samples.len()));
            let end = progress
                .limit
                .saturating_sub(progress.decoded)
                .min(samples.len())
                .max(start);
            progress
                .waiting
                .extend(samples[start..end].iter().copied().map(canonical_sample));
            progress.decoded += samples.len();
            let decoded = progress.decoded;
            self.audio.shared.decoded.send_if_modified(|(known, _)| {
                let more = decoded > *known;
                *known = decoded.max(*known);
                more
            });
        }
        self.audio.shared.grew.notify_all();
    }

    /// The decode ended with `samples`, the whole file.
    pub fn finish(self, samples: Arc<[f32]>) {
        self.audio.end(Some(samples));
    }
}

impl Drop for DecodeProgress {
    fn drop(&mut self) {
        self.audio.end(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn readers_follow_a_decode_to_its_end() {
        let (audio, progress) = DecodingAudio::start();
        progress.begin();
        progress.append(&[0.1, 2.0, f32::NAN]);
        let mut samples = Vec::new();
        assert!(audio.wait_for_more(&mut samples));
        // Published as the whole will hold them: finite and within range.
        assert_eq!(samples, [0.1, 1.0, 0.0]);

        let reader = std::thread::spawn({
            let audio = audio.clone();
            let mut samples = samples.clone();
            move || {
                let more = audio.wait_for_more(&mut samples);
                (more, samples)
            }
        });
        progress.append(&[0.5]);
        assert_eq!(reader.join().unwrap(), (true, vec![0.1, 1.0, 0.0, 0.5]));

        progress.finish(vec![0.1, 1.0, 0.0, 0.5, 0.25].into());
        assert!(!audio.wait_for_more(&mut samples));
        assert_eq!(audio.whole().await.unwrap().0.len(), 5);
    }

    #[tokio::test]
    async fn a_decode_that_stops_short_has_failed() {
        let (audio, progress) = DecodingAudio::start();
        progress.append(&[0.1]);
        let whole = tokio::spawn({
            let audio = audio.clone();
            async move { audio.whole().await }
        });
        drop(progress);
        assert!(whole.await.unwrap().is_err());
        assert!(!audio.wait_for_more(&mut Vec::new()));
    }

    #[tokio::test]
    async fn a_long_file_is_known_before_it_is_decoded() {
        let second = vec![0.1; super::super::CANONICAL_SPEECH_SAMPLE_RATE as usize];
        let (audio, progress) = DecodingAudio::start();
        progress.append(&second);
        progress.append(&second);
        assert!(audio.runs_past(1.5).await);
        let longer = tokio::spawn({
            let audio = audio.clone();
            async move { audio.runs_past(2.0).await }
        });
        progress.finish([second.clone(), second].concat().into());
        assert!(
            !longer.await.unwrap(),
            "two seconds are not longer than two"
        );
    }

    #[test]
    fn only_the_beginning_of_a_file_is_published() {
        let (audio, progress) = DecodingAudio::start();
        progress.append(&vec![0.1; MAX_PUBLISHED_SAMPLES - 1]);
        progress.append(&[0.2, 0.3]);
        progress.append(&[0.4]);
        let mut samples = Vec::new();
        assert!(audio.wait_for_more(&mut samples));
        assert_eq!(samples.len(), MAX_PUBLISHED_SAMPLES);
        assert_eq!(samples.last(), Some(&0.2));
        assert!(!audio.wait_for_more(&mut samples));
    }

    #[test]
    fn a_reader_may_ask_for_more_of_the_file() {
        let (audio, progress) = DecodingAudio::start();
        audio.publish_up_to(MAX_PUBLISHED_SAMPLES + 2);
        progress.append(&vec![0.1; MAX_PUBLISHED_SAMPLES]);
        progress.append(&[0.2, 0.3, 0.4]);
        let mut samples = Vec::new();
        assert!(audio.wait_for_more(&mut samples));
        assert_eq!(samples.len(), MAX_PUBLISHED_SAMPLES + 2);
        assert_eq!(samples.last(), Some(&0.3));
        assert!(!audio.wait_for_more(&mut samples));
    }

    /// The samples between the old limit and the request are gone, so none
    /// after them are published.
    #[test]
    fn asking_after_the_decode_passed_the_limit_leaves_no_gap() {
        let (audio, progress) = DecodingAudio::start();
        progress.append(&vec![0.1; MAX_PUBLISHED_SAMPLES]);
        progress.append(&[0.2]);
        audio.publish_up_to(2 * MAX_PUBLISHED_SAMPLES);
        progress.append(&[0.3]);
        let mut samples = Vec::new();
        assert!(audio.wait_for_more(&mut samples));
        assert_eq!(samples.len(), MAX_PUBLISHED_SAMPLES);
        progress.finish(vec![0.5; 3].into());
        assert!(!audio.wait_for_more(&mut samples));
    }

    /// A second decoder starts over; the reader waits until it passes it.
    #[test]
    fn a_decode_that_starts_over_is_followed_from_where_a_reader_is() {
        let (audio, progress) = DecodingAudio::start();
        progress.append(&[0.1, 0.2]);
        let mut samples = Vec::new();
        assert!(audio.wait_for_more(&mut samples));
        progress.begin();
        progress.append(&[0.1]);
        progress.append(&[0.2, 0.3]);
        assert!(audio.wait_for_more(&mut samples));
        assert_eq!(samples, [0.1, 0.2, 0.3]);
    }
}
