import torch
import librosa
from pyannote.audio import Pipeline

print("Загрузка аудио...")
audio, sample_rate = librosa.load('test3.mp3', sr=16000)
waveform = torch.from_numpy(audio).unsqueeze(0)

audio_dict = {
    'waveform': waveform,
    'sample_rate': sample_rate
}

print("Загрузка модели диаризации...")
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1"
)

print("Запуск диаризации...")
diarization = pipeline(audio_dict)

print("\nРезультаты диаризации:")

# Получаем аннотацию спикеров
annotation = diarization.speaker_diarization

# Выводим все сегменты
for segment, track in annotation.itertracks():
    speaker = annotation.get_labels(track)  # получаем метку спикера
    print(f"{segment.start:.1f}s - {segment.end:.1f}s: {speaker}")