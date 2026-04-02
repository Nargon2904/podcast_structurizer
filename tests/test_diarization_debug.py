import torch
import librosa
from pyannote.audio import Pipeline
import os

print("Загрузка аудио...")
audio, sample_rate = librosa.load('test4.mp3', sr=16000)
waveform = torch.from_numpy(audio).unsqueeze(0)

audio_dict = {
    'waveform': waveform,
    'sample_rate': sample_rate
}

print("Загрузка модели...")
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1"
)

print("Запуск диаризации...")
output = pipeline(audio_dict, num_speakers=2)

print("\nСтруктура output:", type(output))
print("Атрибуты:", dir(output))

# Пробуем разные способы вывода
print("\n=== speaker_diarization ===")
annotation = output.speaker_diarization
print(f"Тип: {type(annotation)}")
print(f"Количество сегментов: {len(annotation)}")

if len(annotation) > 0:
    print("\nСегменты:")
    for segment, track in annotation.itertracks():
        speaker = annotation.get_labels(track)
        print(f"  {segment.start:.1f}s - {segment.end:.1f}s: {speaker}")
else:
    print("Нет сегментов. Пробуем exclusive_speaker_diarization...")
    annotation2 = output.exclusive_speaker_diarization
    print(f"Количество сегментов: {len(annotation2)}")
    for segment, track in annotation2.itertracks():
        speaker = annotation2.get_labels(track)
        print(f"  {segment.start:.1f}s - {segment.end:.1f}s: {speaker}")