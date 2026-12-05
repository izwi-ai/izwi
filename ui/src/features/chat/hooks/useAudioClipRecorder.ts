import { useCallback, useEffect, useRef, useState } from "react";

import { transcodeToWav } from "@/shared/audioUpload";

export type ClipRecorderState = "idle" | "starting" | "recording" | "encoding";

interface ActiveRecording {
  recorder: MediaRecorder;
  stream: MediaStream;
  chunks: Blob[];
  tick: number;
  limit: number;
  /** Where the clip goes, as given to `start`. */
  target: string;
}

const RECORDER_MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
const RECORDING_SAMPLE_RATE = 16_000;
const MICROPHONE_ERROR =
  "Couldn't use the microphone. Allow microphone access and try again.";
const RECORDING_ERROR = "Couldn't finish the recording. Try again.";

function stopTracks(stream: MediaStream) {
  stream.getTracks().forEach((track) => track.stop());
}

function createRecorder(stream: MediaStream): MediaRecorder {
  const mimeType = RECORDER_MIME_TYPES.find((type) =>
    MediaRecorder.isTypeSupported(type),
  );
  return mimeType
    ? new MediaRecorder(stream, { mimeType })
    : new MediaRecorder(stream);
}

/**
 * Records one microphone clip at a time and hands it over as 16 kHz mono
 * 16-bit WAV, which the server certainly decodes. Recording stops by itself
 * at `maxSecs`.
 */
export function useAudioClipRecorder({
  maxSecs,
  onClip,
  onError,
}: {
  maxSecs: number;
  /** The finished clip and the `target` its recording was started with. */
  onClip: (wav: Blob, target: string) => void;
  onError: (message: string) => void;
}) {
  const [state, setState] = useState<ClipRecorderState>("idle");
  const [elapsedSecs, setElapsedSecs] = useState(0);
  const activeRef = useRef<ActiveRecording | null>(null);
  // Bumped on unmount so a microphone or an encode that arrives late is dropped.
  const sessionRef = useRef(0);
  const handlersRef = useRef({ onClip, onError });
  useEffect(() => {
    handlersRef.current = { onClip, onError };
  }, [onClip, onError]);

  useEffect(() => {
    return () => {
      sessionRef.current += 1;
      const active = activeRef.current;
      activeRef.current = null;
      if (!active) {
        return;
      }
      window.clearInterval(active.tick);
      window.clearTimeout(active.limit);
      active.recorder.onstop = null;
      try {
        active.recorder.stop();
      } catch {
        // Already stopped.
      }
      stopTracks(active.stream);
    };
  }, []);

  const stop = useCallback(() => {
    const active = activeRef.current;
    // Already stopping: the recorder hands over its audio shortly.
    if (!active || active.recorder.state === "inactive") {
      return;
    }
    window.clearInterval(active.tick);
    window.clearTimeout(active.limit);
    try {
      active.recorder.stop();
    } catch {
      activeRef.current = null;
      stopTracks(active.stream);
      setState("idle");
      handlersRef.current.onError(RECORDING_ERROR);
    }
  }, []);

  const start = useCallback(
    async (target: string) => {
      if (activeRef.current || state !== "idle") {
        return;
      }
      const session = sessionRef.current;
      setState("starting");
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch {
        if (session === sessionRef.current) {
          setState("idle");
          handlersRef.current.onError(MICROPHONE_ERROR);
        }
        return;
      }
      if (session !== sessionRef.current) {
        stopTracks(stream);
        return;
      }

      try {
        const recorder = createRecorder(stream);
        const active: ActiveRecording = {
          recorder,
          stream,
          chunks: [],
          tick: 0,
          limit: 0,
          target,
        };
        recorder.ondataavailable = (event) => {
          if (event.data.size > 0) {
            active.chunks.push(event.data);
          }
        };
        recorder.onstop = () => {
          if (activeRef.current !== active) {
            return;
          }
          activeRef.current = null;
          stopTracks(stream);
          setState("encoding");
          const recorded = new Blob(active.chunks, {
            type: recorder.mimeType || "audio/webm",
          });
          void transcodeToWav(recorded, RECORDING_SAMPLE_RATE)
            .then((wav) => {
              if (session === sessionRef.current) {
                handlersRef.current.onClip(wav, active.target);
              }
            })
            .catch(() => {
              if (session === sessionRef.current) {
                handlersRef.current.onError(RECORDING_ERROR);
              }
            })
            .finally(() => {
              if (session === sessionRef.current) {
                setState("idle");
              }
            });
        };
        recorder.start();
        activeRef.current = active;
        const startedAt = Date.now();
        active.tick = window.setInterval(() => {
          setElapsedSecs(Math.floor((Date.now() - startedAt) / 1000));
        }, 250);
        active.limit = window.setTimeout(stop, maxSecs * 1000);
        setElapsedSecs(0);
        setState("recording");
      } catch {
        stopTracks(stream);
        setState("idle");
        handlersRef.current.onError(MICROPHONE_ERROR);
      }
    },
    [maxSecs, state, stop],
  );

  return { state, elapsedSecs, start, stop };
}
