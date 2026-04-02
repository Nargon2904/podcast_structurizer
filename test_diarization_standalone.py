import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.diarization import SpeakerDiarizer

print("Инициализация диаризатора...")
diarizer = SpeakerDiarizer()

audio_file = "test4.mp3"
print(f"Обработка файла: {audio_file}")

segments = diarizer.diarize(audio_file, num_speakers=2)

print(f"\nНайдено {len(segments)} сегментов:")
for seg in segments:
    print(f"  {seg['start']:.1f}s - {seg['end']:.1f}s: {seg['speaker']}")