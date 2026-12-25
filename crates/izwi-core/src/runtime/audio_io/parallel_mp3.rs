//! Decodes a long MP3 on several threads.
//!
//! An MP3 frame depends on a bounded stretch before it: up to 511 bytes of
//! earlier frames (the bit reservoir), and the filter state its predecessor
//! left. So each thread starts a few packets early ([`warm_up_start`]) with a
//! decoder of its own, drops what those produce, and from its first packet on
//! decodes the samples one decoder would, to the bit. Anything unusual (a
//! damaged packet, a change of rate or channels) hands the whole file back
//! to the ordinary decode, which owns those cases and their errors.

use symphonia::core::codecs::audio::well_known::CODEC_ID_MP3;
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::packet::Packet;

use super::{
    downmix_decoded_packet, open_encoded_track, AudioDecodeLimits, CanonicalAccumulator,
    DecodeProgress, EncodedTrack, CANONICAL_SPEECH_SAMPLE_RATE,
};
use crate::audio::AudioSourceMetadata;
use crate::error::{Error, Result};

/// Packets decoded together: about 107 s of 44.1 kHz audio, 19 MB of samples.
const WINDOW_PACKETS: usize = 4096;
/// The furthest a frame's data may start before the frame.
const RESERVOIR_BYTES: usize = 511;
/// Frame bytes that never hold reservoir data: header, CRC, side information.
const FRAME_OVERHEAD_BYTES: usize = 38;
/// Packets before the reservoir's that rebuild the filter state.
const FILTER_PACKETS: usize = 3;
const MIN_WARM_UP_PACKETS: usize = 12;

/// The first packet a decoder must see to decode packet `first` as one that
/// started with the file does.
fn warm_up_start(packets: &[Packet], first: usize) -> usize {
    let mut start = first.saturating_sub(FILTER_PACKETS);
    let mut reservoir = 0;
    while start > 0 && reservoir < RESERVOIR_BYTES {
        start -= 1;
        reservoir += packets[start]
            .data
            .len()
            .saturating_sub(FRAME_OVERHEAD_BYTES);
    }
    start.min(first.saturating_sub(MIN_WARM_UP_PACKETS))
}

/// One stretch of decoded packets, or `None` when it needs the ordinary
/// decode.
struct Decoded {
    mono: Vec<f32>,
    sample_rate: u32,
    channels: usize,
}

fn decode_packets(
    codec_params: &AudioCodecParameters,
    packets: &[Packet],
    range: std::ops::Range<usize>,
) -> Option<Decoded> {
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(codec_params, &AudioDecoderOptions::default())
        .ok()?;
    let mut mono = Vec::new();
    let mut format = None;
    for index in warm_up_start(packets, range.start)..range.end {
        let decoded = match decoder.decode(&packets[index]) {
            Ok(decoded) => decoded,
            // The reservoir is still filling. A damaged packet here is also
            // the last packet of the stretch before, which reports it.
            Err(_) if index < range.start => continue,
            Err(_) => return None,
        };
        if index < range.start {
            continue;
        }
        let channels = decoded.spec().channels().count().max(1);
        let spec = (decoded.spec().rate(), channels);
        if *format.get_or_insert(spec) != spec {
            return None;
        }
        downmix_decoded_packet(&decoded, channels, &mut mono).ok()?;
    }
    let (sample_rate, channels) = format?;
    Some(Decoded {
        mono,
        sample_rate,
        channels,
    })
}

/// Decode an MP3 to canonical speech on `threads` threads, or `None` for a
/// file that is not one or that the ordinary decode must take.
pub(super) fn decode(
    audio_bytes: &[u8],
    limits: AudioDecodeLimits,
    threads: usize,
    progress: Option<&DecodeProgress>,
) -> Result<Option<(Vec<f32>, AudioSourceMetadata)>> {
    let Ok(track) = open_encoded_track(audio_bytes) else {
        return Ok(None);
    };
    let EncodedTrack {
        container,
        mut format,
        id,
        codec_params,
    } = track;
    if codec_params.codec != CODEC_ID_MP3 {
        return Ok(None);
    }
    let mut accumulator = CanonicalAccumulator::new(
        limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE)?,
        threads,
        progress,
    );
    let mut source: Option<(u32, usize)> = None;
    // The window's packets, after the ones its first packet warms up on.
    let mut packets: Vec<Packet> = Vec::new();
    let mut first = 0;
    let mut ended = false;
    while !ended {
        while packets.len() < first + WINDOW_PACKETS {
            match format.next_packet() {
                Ok(Some(packet)) if packet.track_id == id => packets.push(packet),
                Ok(Some(_)) => {}
                Ok(None) => {
                    ended = true;
                    break;
                }
                Err(SymphoniaError::IoError(error))
                    if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    ended = true;
                    break;
                }
                Err(_) => return Ok(None),
            }
        }
        if packets.len() == first {
            break;
        }
        let share = (packets.len() - first).div_ceil(threads.max(1));
        let window = packets.as_slice();
        let codec_params = &codec_params;
        let decoded = std::thread::scope(|scope| {
            let others = (first + share..window.len())
                .step_by(share)
                .map(|start| {
                    let range = start..(start + share).min(window.len());
                    scope.spawn(move || decode_packets(codec_params, window, range))
                })
                .collect::<Vec<_>>();
            let own = first..(first + share).min(window.len());
            let mut decoded = vec![decode_packets(codec_params, window, own)];
            decoded.extend(
                others
                    .into_iter()
                    .map(|worker| worker.join().ok().flatten()),
            );
            decoded
        });
        for part in decoded {
            let Some(part) = part else {
                return Ok(None);
            };
            let format = (part.sample_rate, part.channels);
            if *source.get_or_insert(format) != format {
                return Ok(None);
            }
            let channels = u16::try_from(part.channels).unwrap_or(u16::MAX);
            limits.validate_format(part.sample_rate, channels)?;
            accumulator.ensure(part.sample_rate)?;
            accumulator.push(&part.mono)?;
        }
        let keep = warm_up_start(&packets, packets.len());
        packets.drain(..keep);
        first = packets.len();
    }
    let Some((sample_rate, channels)) = source else {
        return Ok(None);
    };
    let samples = accumulator.finish()?;
    if samples.is_empty() {
        return Ok(None);
    }
    Ok(Some((
        samples,
        AudioSourceMetadata {
            container,
            codec: "mp3".to_string(),
            sample_rate,
            channel_count: u16::try_from(channels)
                .map_err(|_| Error::InvalidInput("Audio has too many channels".to_string()))?,
        },
    )))
}

#[cfg(test)]
mod tests {
    use super::super::{decode_encoded_track, DecodeErrorMode, DecodeOutputRate};
    use super::*;

    /// 116 s of speech, longer than one window.
    fn speech() -> Vec<u8> {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        std::fs::read(data.join("diarization-2.mp3")).unwrap()
    }

    fn one_thread(bytes: &[u8], mode: DecodeErrorMode) -> Result<(Vec<f32>, AudioSourceMetadata)> {
        decode_encoded_track(
            bytes,
            mode,
            AudioDecodeLimits::canonical_speech(3600),
            DecodeOutputRate::CanonicalSpeech { progress: None },
            1,
        )
    }

    fn assert_same(
        left: &(Vec<f32>, AudioSourceMetadata),
        right: &(Vec<f32>, AudioSourceMetadata),
    ) {
        assert_eq!(left.1, right.1);
        assert_eq!(left.0.len(), right.0.len());
        assert!(left
            .0
            .iter()
            .zip(&right.0)
            .all(|(left, right)| left.to_bits() == right.to_bits()));
    }

    #[test]
    fn threads_decode_the_samples_one_decoder_does() {
        let bytes = speech();
        let expected = one_thread(&bytes, DecodeErrorMode::Strict).unwrap();
        for threads in [1, 3, 4] {
            let decoded = decode(
                &bytes,
                AudioDecodeLimits::canonical_speech(3600),
                threads,
                None,
            )
            .unwrap()
            .expect("an intact MP3 decodes on several threads");
            assert_same(&decoded, &expected);
        }
    }

    /// A damaged file is the ordinary decode's: it either comes back to it or
    /// holds what it would have produced.
    #[test]
    fn a_damaged_file_decodes_as_before() {
        let intact = speech();
        for at in [0.1, 0.5, 0.9] {
            let mut bytes = intact.clone();
            let start = (bytes.len() as f64 * at) as usize;
            bytes[start..start + 3000].fill(0xA5);
            let limits = AudioDecodeLimits::canonical_speech(3600);
            if let Some(decoded) = decode(&bytes, limits, 4, None).unwrap() {
                let expected = one_thread(&bytes, DecodeErrorMode::Permissive).unwrap();
                assert_same(&decoded, &expected);
            }
        }
    }

    #[test]
    fn audio_past_the_duration_limit_is_refused() {
        let error = decode(&speech(), AudioDecodeLimits::canonical_speech(60), 4, None)
            .expect_err("116 s is past a 60 s limit");
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
    }

    #[test]
    fn other_formats_are_left_to_the_ordinary_decode() {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let limits = AudioDecodeLimits::canonical_speech(3600);
        let wav = std::fs::read(data.join("fox.wav")).unwrap();
        assert!(decode(&wav, limits, 4, None).unwrap().is_none());
        assert!(decode(b"not audio", limits, 4, None).unwrap().is_none());
    }
}
