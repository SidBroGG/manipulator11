# Автономный 6-DOF манипулятор (Raspberry Pi Zero 1.1 W + Compute Host)

Прототип автономной 6-DOF руки-манипулятора с распознаванием жеста указания пальцем на стол, визуальным доведением по камере на клешне и лазерному дальномеру, захватом объекта и переносом к руке пользователя.

Подробные правила архитектуры, распиновка и требования безопасности зафиксированы в [AGENTS.md](AGENTS.md).

## Особенности установки на Raspberry Pi Zero 1.1 W

> **Важно про Raspberry Pi OS Trixie:** В Raspberry Pi OS **Trixie** пакет `pigpio` удалён из стандартного репозитория `apt`.
> Для RPi Zero 1.1 W выберите один из двух вариантов:
> 1. Использовать образ **Raspberry Pi OS Bookworm** (`sudo apt install pigpio python3-pigpio`).
> 2. Собрать **pigpio v79** из исходников на Trixie:
> ```bash
> sudo apt update && sudo apt install -y build-essential git python3-setuptools
> git clone https://github.com/joan2937/pigpio.git -b v79
> cd pigpio
> make -j4
> sudo make install
> sudo systemctl enable pigpiod
> sudo systemctl start pigpiod
> ```

### Установка зависимостей на Raspberry Pi
```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-zmq i2c-tools
pip install -r requirements-rpi.txt --break-system-packages
```
Убедитесь, что I2C и камера включены (`sudo raspi-config`), а демон `pigpiod` запущен:
```bash
sudo pigpiod
```

### Установка зависимостей на ноутбуке (Host)
Требуется Python 3.11+:
```bash
pip install -r requirements-host.txt
```
Для работы распознавания жестов скачайте модель MediaPipe `hand_landmarker.task` в `models/hand_landmarker.task` (при отсутствии модели или камеры в режиме `--mock` используется симуляция).

## Калибровка сервоприводов
Перед первым запуском откалибруйте `us_min` и `us_max` (особенно для несущих `Shoulder A`, `Shoulder B`, `Elbow` и `Wrist Pitch`):
```bash
python scripts/calibrate_servos.py --config config.json
```
Утилита поддерживает постоянное активное ШИМ-удержание на всех несущих сервах во время настройки.

## Запуск

### Тестовый запуск без железа (`--mock`)
Терминал 1 (эмулятор RPi):
```bash
python -m rpi_client.server --mock
```
Терминал 2 (вычислительный хост):
```bash
python -m host_brain.main --mock --no-gui
```

### Боевой запуск
1. На Raspberry Pi (укажите IP ноутбука / RPi в `config.json`):
```bash
python -m rpi_client.server --config config.json
```
2. На ноутбуке:
```bash
python -m host_brain.main --config config.json
```

## Тестирование
```bash
python -m unittest discover -s tests -v
```
