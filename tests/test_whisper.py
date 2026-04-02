import whisper

# Загрузка маленькой модели (быстрая, можно проверить)
model = whisper.load_model("tiny")  # tiny, base, small, medium, large

# Транскрибация (укажи путь к любому аудиофайлу)
result = model.transcribe("test.wav", language="ru")

print("Распознанный текст:")
print(result["text"])