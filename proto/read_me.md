1. Скачивание архива
в корне проекта:
curl -L "https://github.com/FinamWeb/finam-trade-api/archive/refs/heads/main.zip" -o finam.zip
curl -L "https://github.com/Tinkoff/investAPI/archive/refs/heads/main.zip" -o tinkoff.zip

2. Распаковка папки proto
В ZIP-архивах от GitHub папка внутри всегда называется название-репозитория-название-ветки:
bash
# Распаковываем FINAM
unzip finam.zip "finam-trade-api-main/proto/*"

# Перемещаем её в корень своего проекта
mv finam-trade-api-main/proto tradehub/proto/

# Удаляем временный архив и пустую папку
rm -rf finam-trade-api-main finam.zip
Используйте код с осторожностью.


# Распаковываем TINKOFF
unzip tinkoff.zip "investAPI-main/src/docs/contracts/*"

# Создаем папку для Тинькофф в твоем проекте
mkdir -p tradehub/proto/tinkoff

# Переносим файлы (используем правильный путь из архива)
mv investAPI-main/src/docs/contracts/* tradehub/proto/tinkoff/

# Удаляем временный мусор
rm -rf investAPI-main tinkoff.zip

1. Компилируем Тинькофф (из его папки в корень proto):
bash
cd ~/myproject/tradehub/proto/tinkoff
# Компилируем всё "плоско", но результат кладем на уровень выше (в proto)
python -m grpc_tools.protoc \
    -I . \
    --python_out=.. \
    --grpc_python_out=.. \
    *.proto
Используйте код с осторожностью.

2. Компилируем Финам и зависимости (из папки proto):
bash
cd ~/myproject/tradehub/proto
# Компилируем Финам, Google и Gateway. Результат кладем прямо здесь (плоско)
find . -name "*.proto" -not -path "./tinkoff/*" | xargs python -m grpc_tools.protoc \
    -I . \
    --python_out=. \
    --grpc_python_out=.
Используйте код с осторожностью.

3. Отрезаем пути через sed (из корня ~/myproject):
Теперь все _pb2.py лежат в одной папке tradehub/proto/. Сделаем их импорты относительными.
bash
cd ~/myproject/tradehub/proto

# 1. Убираем префиксы папок, делаем импорты плоскими
find . -maxdepth 1 -name "*_pb2*.py" -exec sed -i 's/from google\.api/from ./g' {} +
find . -maxdepth 1 -name "*_pb2*.py" -exec sed -i 's/from grpc\.gateway/from ./g' {} +
find . -maxdepth 1 -name "*_pb2*.py" -exec sed -i 's/import \([^ ]*\)_pb2/from . import \1_pb2/g' {} +

# 2. ВОЗВРАЩАЕМ системные либы (чтобы не упал сервер)
find . -maxdepth 1 -name "*_pb2*.py" -exec sed -i 's/from \. import descriptor/from google.protobuf import descriptor/g' {} +
find . -maxdepth 1 -name "*_pb2*.py" -exec sed -i 's/import grpc/import grpc/g' {} +
Используйте код с осторожностью.



