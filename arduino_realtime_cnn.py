# pip install pyserial torch numpy pynput
import serial
import time
import torch
import numpy as np
from collections import deque
from pynput.keyboard import Key, Controller


# Настройки


SERIAL_PORT = "COM4"     # указать порт
BAUD_RATE = 115200        # скорость Arduino (оставьте такую)
FS = 100                  # частота дискретизации Arduino
WINDOW_SIZE = 8           # 8 отсчёта = 80 мс буфер
THRESHOLD = 0.7           # порог вероятности моргания
MODEL_PATH = "blink_model.pt"  # путь к PyTorch модели

keyboard = Controller()


# Загрузка обученной модели


from model import BlinkNet   # 1D CNN
model = BlinkNet()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


# Функция инференса


def detect_blink(buffer_8):
    """
    buffer_8 — массив длиной 8 (8 отсчёта за 80 мс)
    """
    x = torch.tensor(buffer_8, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        prob = torch.sigmoid(out).item()
    return prob > THRESHOLD


# Подключение к COM-порту


print(f"[INFO] Открываю порт {SERIAL_PORT}...")
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)
print("[INFO] Arduino подключен!")


# Основной цикл: чтение → буфер → CNN → действие


buffer = deque(maxlen=WINDOW_SIZE)

print("[INFO] Начинаю чтение данных с Arduino...")

while True:
    try:
        line = ser.readline().decode("utf-8").strip()

        if not line:
            continue

        try:
            value = float(line)
        except ValueError:
            print("Некорректные данные:", line)
            continue

        buffer.append(value)

        # Ждём пока буфер наполнится 4 отсчётами
        if len(buffer) < WINDOW_SIZE:
            continue

        # Конвертируем буфер в numpy
        arr = np.array(buffer, dtype=np.float32)

        # CNN: обнаружено моргание?
        if detect_blink(arr):
            print("[TRIGGER] МОРГАНИЕ ОБНАРУЖЕНО → Нажимаю стрелку вправо")
            keyboard.press(Key.right)
            keyboard.release(Key.right)
            time.sleep(0.2)  # защита от двойных триггеров

    except KeyboardInterrupt:
        print("Остановлено пользователем")
        ser.close()
        break

    except Exception as e:
        print("Ошибка:", e)
