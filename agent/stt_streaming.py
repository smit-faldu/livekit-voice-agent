"""Local "streaming" speech-to-text: faster-whisper with live interim transcripts.

Whisper is a batch model: it needs a whole clip, it can't eat audio chunk by chunk.
We fake streaming the simple way:

  frames -> Silero VAD
     START_OF_SPEECH  -> start collecting the utterance
     while speaking   -> every INTERIM_EVERY s of speech, re-run Whisper on all audio so far
                         -> INTERIM_TRANSCRIPT (live captions)
     END_OF_SPEECH    -> run Whisper on the whole utterance -> FINAL_TRANSCRIPT

This is LiveKit's StreamAdapter (VAD + batch STT -> FINAL only) plus the interim step.
Cost: extra Whisper runs while you talk (CPU). An interim is skipped while Whisper is busy.

Debug: set SAVE_UTTERANCES=<dir> to save each utterance as WAV + transcript,
then compare Whisper sizes on your voice with agent/compare_stt.py.

Self-check: uv run agent/stt_streaming.py speech.wav
"""

import asyncio
import os
import time
import wave
from pathlib import Path

from livekit import rtc
from livekit.agents import stt, utils
from livekit.agents.language import LanguageCode
from livekit.agents.stt import STTCapabilities
from livekit.agents.stt.stream_adapter import StreamAdapter, StreamAdapterWrapper
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.vad import VAD, VADEventType

INTERIM_EVERY = 1.0  # seconds of new speech between interim transcripts
SAVE_DIR = os.getenv("SAVE_UTTERANCES")


class WhisperStreamingSTT(StreamAdapter):
    """A batch STT (WhisperSTT) + VAD turned into a streaming STT with interim results."""

    def __init__(self, *, stt: stt.STT, vad: VAD) -> None:
        super().__init__(stt=stt, vad=vad)
        self._capabilities = STTCapabilities(streaming=True, interim_results=True)  # base says False

    def stream(
        self, *, language: NotGivenOr[str] = NOT_GIVEN, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "InterimStream":
        return InterimStream(self, vad=self._vad, wrapped_stt=self._stt, language=language, conn_options=conn_options)



class InterimStream(StreamAdapterWrapper):
    async def _run(self) -> None:
        vad_stream = self._vad.stream()
        speech: list[rtc.AudioFrame] = []  # current utterance so far (empty = not speaking)
        interim_task: asyncio.Task | None = None
        covered = 0.0  # seconds of speech the last interim covered

        async def recognize(frames: list[rtc.AudioFrame]) -> str:
            ev = await self._wrapped_stt.recognize(
                buffer=utils.merge_frames(frames), language=self._language, conn_options=self._wrapped_stt_conn_options
            )
            return ev.alternatives[0].text if ev.alternatives else ""

        async def interim(frames: list[rtc.AudioFrame]) -> None:
            text = await recognize(frames)
            if text and speech:  # utterance not finished yet, else FINAL replaces it
                self._event_ch.send_nowait(_event(stt.SpeechEventType.INTERIM_TRANSCRIPT, text))

        async def forward_input() -> None:
            async for item in self._input_ch:
                if isinstance(item, self._FlushSentinel):
                    vad_stream.flush()
                else:
                    vad_stream.push_frame(item)
            vad_stream.end_input()

        async def process_vad() -> None:
            nonlocal interim_task, covered, speech
            async for ev in vad_stream:
                if ev.type == VADEventType.START_OF_SPEECH:
                    speech, covered = list(ev.frames), 0.0  # frames include the prefix padding
                    self._event_ch.send_nowait(stt.SpeechEvent(stt.SpeechEventType.START_OF_SPEECH))

                elif ev.type == VADEventType.INFERENCE_DONE and speech:
                    speech.extend(ev.frames)
                    busy = interim_task is not None and not interim_task.done()
                    if not busy and ev.speech_duration - covered >= INTERIM_EVERY:
                        covered = ev.speech_duration
                        interim_task = asyncio.create_task(interim(list(speech)))

                elif ev.type == VADEventType.END_OF_SPEECH:
                    speech = []
                    end_time = time.time() - ev.silence_duration
                    self._event_ch.send_nowait(stt.SpeechEvent(stt.SpeechEventType.END_OF_SPEECH, speech_end_time=end_time))
                    if interim_task:  # Whisper runs one clip at a time anyway; wait, its text is dropped
                        await interim_task
                    text = await recognize(ev.frames)
                    if text:
                        final = _event(stt.SpeechEventType.FINAL_TRANSCRIPT, text)
                        final.speech_end_time = end_time
                        self._event_ch.send_nowait(final)
                        if SAVE_DIR:
                            _save_utterance(utils.merge_frames(ev.frames), text)

        tasks = [asyncio.create_task(forward_input()), asyncio.create_task(process_vad())]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.cancel_and_wait(*tasks, *([interim_task] if interim_task else []))
            await vad_stream.aclose()


def _event(kind: stt.SpeechEventType, text: str) -> stt.SpeechEvent:
    return stt.SpeechEvent(type=kind, alternatives=[stt.SpeechData(language=LanguageCode("en"), text=text)])


def _save_utterance(frame: rtc.AudioFrame, text: str) -> None:
    out = Path(SAVE_DIR)
    out.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S")
    with wave.open(str(out / f"{name}.wav"), "wb") as w:
        w.setnchannels(frame.num_channels), w.setsampwidth(2), w.setframerate(frame.sample_rate)
        w.writeframes(bytes(frame.data))
    (out / f"{name}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    # Feed a wav in real time (10 ms frames) + 1 s silence, print every event with its time.
    import sys

    from livekit.plugins import silero

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from agent.stt_local import WhisperSTT

    async def main(path: str) -> None:
        wav = wave.open(path)
        rate, ch, step = wav.getframerate(), wav.getnchannels(), wav.getframerate() // 100
        pcm = wav.readframes(wav.getnframes()) + bytes(rate * 2 * ch)  # + 1 s silence
        engine = WhisperStreamingSTT(stt=WhisperSTT(model="base.en"), vad=silero.VAD.load(min_silence_duration=0.3))
        stream = engine.stream()
        t0 = time.perf_counter()

        async def feed() -> None:
            for i in range(0, len(pcm) // (2 * ch) - step + 1, step):
                stream.push_frame(rtc.AudioFrame(pcm[i * 2 * ch : (i + step) * 2 * ch], rate, ch, step))
                await asyncio.sleep(0.01)
            stream.end_input()

        feeder = asyncio.create_task(feed())
        kinds = []
        async for ev in stream:
            kinds.append(ev.type)
            text = ev.alternatives[0].text if ev.alternatives else ""
            print(f"{time.perf_counter() - t0:5.2f}s {ev.type.value:20} {text!r}")
        await feeder
        assert stt.SpeechEventType.FINAL_TRANSCRIPT in kinds, "no FINAL transcript"

    asyncio.run(main(sys.argv[1]))
