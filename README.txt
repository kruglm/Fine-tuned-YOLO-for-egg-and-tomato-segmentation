==============================================================================
УСТАНОВКА И ЗАПУСК
==============================================================================

Проект можно запустить двумя способами: через Docker (рекомендуется) или 
напрямую через Python.

------------------------------------------------------------------------------
СПОСОБ 1: Запуск через Docker (рекомендуется)
------------------------------------------------------------------------------

Требования:
  - Docker Engine 20.10+

Шаги:

1. Соберите образ:
   
   $ docker build -t yolo-segmentation:cpu .

2. Запустите контейнер:
   
   $ docker run -d \
       --name yolo-app \
       -p 8501:8501 \
       yolo-segmentation:cpu

3. Откройте приложение в браузере:
   
   → http://localhost:8501

Управление контейнером:

  # Просмотр логов
  $ docker logs -f yolo-app

  # Остановка
  $ docker stop yolo-app

  # Запуск после остановки
  $ docker start yolo-app

  # Удаление контейнера
  $ docker rm yolo-app


------------------------------------------------------------------------------
СПОСОБ 2: Прямой запуск через Python
------------------------------------------------------------------------------

Требования:
  - Python 3.11
  - pip
  - Системные библиотеки для OpenCV (см. ниже)

Шаги:

1. Создайте и активируйте виртуальное окружение:

   $ python3.11 -m venv venv
   $ source venv/bin/activate        # Linux/macOS
   $ venv\Scripts\activate           # Windows

2. Установите системные зависимости для OpenCV:

   Для Ubuntu/Debian:
   $ sudo apt-get update && sudo apt-get install -y \
       libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1

   Для Arch Linux:
   $ sudo pacman -S libgl libxcb libxkbcommon

   Для macOS (Homebrew):
   $ brew install libomp

3. Установите Python-зависимости:

   # Сначала установите PyTorch CPU-версию из специального индекса:
   $ pip install --extra-index-url https://download.pytorch.org/whl/cpu \
       torch==2.4.0+cpu torchvision==0.19.0+cpu

   # Затем остальные зависимости:
   $ pip install -r requirements.txt

4. Убедитесь, что файл весов модели best.pt находится в корне проекта:

   $ ls -lh best.pt

5. Запустите приложение:

   $ streamlit run app.py

6. Откройте приложение в браузере (откроется автоматически):
   
   → http://localhost:8501

