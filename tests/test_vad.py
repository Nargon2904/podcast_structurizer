import torch
import librosa

# Загрузка модели Silero-VAD
model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', trust_repo=True)
(get_speech_timestamps, _, _, _, _) = utils

# Загрузка аудио через librosa (автоматически конвертирует в нужный формат)
audio, sample_rate = librosa.load('test.wav', sr=16000)  # приводим к 16kHz
wav = torch.from_numpy(audio).unsqueeze(0)  # добавляем размерность для модели

# Детекция речи
speech_timestamps = get_speech_timestamps(wav, model, sampling_rate=16000)

print("Найденные речевые сегменты:")
for ts in speech_timestamps:
    print(f"  {ts['start']/16000:.2f}s - {ts['end']/16000:.2f}s")