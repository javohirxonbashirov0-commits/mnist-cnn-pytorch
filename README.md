# 🧠 MNIST CNN Model

## 📊 Dataset

- MNIST — 28x28 o‘lchamli grayscale rasmlar
- 10 ta class: (0–9)
- Train: 60,000
- Test: 10,000

---

## 📦 Kutubxonalar

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
```

### 🔹 Tushuntirish:

- `torch` → tensor va hisoblashlar
- `nn` → model arxitekturasi (layerlar)
- `optim` → modelni o‘qitish (optimizerlar)
- `datasets` → dataset yuklash
- `transforms` → data preprocessing
- `DataLoader` → batch qilib berish

---

## 🔄 Data tayyorlash

```python
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset  = datasets.MNIST(root='./data', train=False, transform=transform, download=True)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)
```

### 📌 Izoh:

- `ToTensor()` → rasmni tensor qiladi (0–255 → 0–1)
- `train=True` → train dataset
- `train=False` → test dataset
- `batch_size=64` → 64 ta rasm bir batch
- `shuffle=True` → train data aralashtiriladi

---

## 🏗 Model Arxitekturasi

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        # 1-blok
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)

        # 2-blok
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)

        # Fully Connected
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # (1,28,28) → (16,14,14)
        x = self.pool(self.relu(self.conv2(x)))  # (16,14,14) → (32,7,7)

        x = x.view(-1, 32 * 7 * 7)

        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x
```

---

## 🧠 Shape o‘zgarishi

- Input: (1, 28, 28)
- Conv1 → (16, 28, 28)
- Pool → (16, 14, 14)
- Conv2 → (32, 14, 14)
- Pool → (32, 7, 7)
- Flatten → (1568)

---

## ⚙️ Training sozlamalari

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

### 📌 Izoh:

- `device` → CPU yoki GPU tanlash
- `model.to(device)` → modelni o‘tkazish
- `CrossEntropyLoss` → xatolikni o‘lchash
- `Adam` → optimizer

---

## 🔥 Training (o‘qitish)

```python
epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
```

---

## 🧪 Evaluation (test)

```python
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")
```

---

## 🎯 Natija

- Model MNIST datasetda yuqori aniqlik beradi (~97–99%)

---

## 🔥 Xulosa

- CNN → rasm classification uchun ishlatiladi
- Conv → feature chiqaradi
- Pooling → o‘lchamni kamaytiradi
- Fully Connected → class beradi
- CrossEntropy → xatoni o‘lchaydi
- Adam → modelni o‘rgatadi

---

## 🚀 Qo‘shimcha (improvement)

- Dropout qo‘shish
- Epoch oshirish
- Data augmentation
- Learning rate tuning

---

Keng roq chuntrish

Kutubxonalar

1. 🧠 import torch
   👉 Bu — asosiy kutubxona
   Nima uchun kerak?
   Tensorlar bilan ishlash (raqamlar, massivlar)
   GPU ishlatish
   Deep learning asosiy engine
   📌 Oddiy qilib:
   torch — bu hamma narsaning asosi

import torch.nn as nn

👉 Neural Network qurish uchun

Nima uchun kerak?
Layerlar yaratish:
nn.Conv2d → CNN
nn.Linear → Fully Connected
nn.ReLU → Aktivatsiya
📌 Oddiy qilib:
nn — bu modelni qurish uchun LEGO detallar

import torch.optim as optim
👉 Modelni o‘rgatish (training) uchun
Nima uchun kerak?
Optimizerlar:
Adam
SGD
📌 Oddiy qilib:
optim — bu modelni qanday o‘rganishini boshqaradi

from torchvision import datasets, transforms
🔹 datasets
👉 Tayyor datasetlar
Nima uchun kerak?
datasets.MNIST → raqamlar dataseti
Datasetni yuklab beradi

transforms
👉 Data preprocessing
Nima uchun kerak?
Rasmni tensor qilish: ToTensor()
Normalize qilish
📌 Oddiy qilib:
datasets — data beradi
transforms — datani tayyorlaydi

from torch.utils.data import DataLoader
👉 Batch qilib berish
Nima uchun kerak?
Datasetni kichik qismlarga bo‘ladi (batch)
Trainingni tezlashtiradi
📌 Oddiy qilib:
DataLoader — bu datani bo‘lib, modelga beruvchi “transport”

Xulosa:
torch → tensor va hisoblashlar
nn → model arxitekturasi
optim → modelni o‘qitish
datasets → dataset yuklash
transforms → data preprocessing
DataLoader → batch qilib berish

2. 1.Transform (ma’lumotni tayyorlash)

transform = transforms.ToTensor()
Nima qiladi?
👉 Rasmni tensorga aylantiradi
MNIST rasmlar aslida: PIL Image
Model esa: tensor bilan ishlaydi
📌 Bundan tashqari:
Pixel qiymatlar 0–255 → 0–1 ga o‘tadi

train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)

2.1 train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
Parametrlar:
root='./data' → dataset qayerga saqlanadi
train=True → bu train dataset
transform=transform → har bir rasmga ToTensor() qo‘llanadi
download=True → agar yo‘q bo‘lsa, yuklab oladi
📌 Natija:
👉 60,000 ta rasm (o‘qitish uchun)

3. Test dataset
   test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
   Farqi:
   train=False → bu test dataset
   📌 Natija:
   👉 10,000 ta rasm (tekshirish uchun)

4. DataLoader (train)
   Nima qiladi?

👉 Datasetni batchlarga bo‘ladi
Parametrlar:
batch_size=64 → har safar 64 ta rasm beradi
shuffle=True → har epochda aralashtiradi
📌 Nega kerak?
👉 Model yaxshiroq o‘rganadi (overfitting kamayadi)

5. DataLoader (test)
   test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
   Farqi:
   shuffle=False → testda tartib muhim emas, aralashtirmasa ham bo‘ladi

1. Class yaratish
   class CNN(nn.Module):
   👉 Siz neural network model yaratyapsiz
   👉 nn.Module — PyTorchdagi barcha modellarning bazasi

1. **init**() — modelni qurish
   def **init**(self):
   super(CNN, self).**init**()

👉 Bu yerda:

Layerlar yaratiladi
super() → PyTorchga “men modelman” deb bildiradi
🔹 1-BLOK (Conv + ReLU + Pool)
self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
self.pool = nn.MaxPool2d(2, 2)
🧠 Nima bo‘ladi?

👉 Conv2d(1,16):

1 kanal (grayscale) → 16 kanalga o‘tadi
16 ta filter ishlaydi

👉 kernel_size=3 → 3x3 filter
👉 padding=1 → rasm o‘lchami saqlanadi

🔹 2-BLOK
self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)

👉 Endi:

16 → 32 kanal
Model yanada ko‘proq feature o‘rganadi
🔹 Fully Connected
self.fc1 = nn.Linear(32 _ 7 _ 7, 128)
self.fc2 = nn.Linear(128, 10)
🧠 Nega 3277?

👉 Chunki:

28 → 14 → 7 (2 ta pooling)
Oxirida: 32 ta kanal, 7x7 o‘lcham

📌 32 _ 7 _ 7 = 1568

🔹 Aktivatsiya
self.relu = nn.ReLU()

👉 Manfiy qiymatlarni 0 qiladi

🚀 3. forward() — ma’lumot qanday o‘tadi
def forward(self, x):

👉 Bu yerda:

Input kiradi
Output chiqadi
🔥 1-bosqich
x = self.pool(self.relu(self.conv1(x)))
🔄 O‘zgarish:
(1, 28, 28)
→ Conv → (16, 28, 28)
→ ReLU → o‘zgarmaydi
→ Pool → (16, 14, 14)

🔥 2-bosqich
x = self.pool(self.relu(self.conv2(x)))

🔄 O‘zgarish:
(16, 14, 14)
→ Conv → (32, 14, 14)
→ Pool → (32, 7, 7)

🔥 Flatten
x = x.view(-1, 32 _ 7 _ 7)
👉 3D → 1D qiladi
📌 (batch, 32,7,7) → (batch, 1568)

🔥 Fully Connected
x = self.relu(self.fc1(x))
x = self.fc2(x)

👉 1568 → 128 → 10

📌 10 → bu raqamlar (0–9)
🎯 Output
return x

👉 Natija:
10 ta qiymat (logits)
Qaysi biri katta → o‘sha class

Device (CPU yoki GPU tanlash)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
🧠 Nima bo‘lyapti?

👉 Kompyuterda GPU (videokarta) bor-yo‘qligini tekshiradi

Agar bor bo‘lsa → "cuda" (GPU ishlaydi 🚀)
Bo‘lmasa → "cpu"
📌 Nega kerak?

👉 GPU:

Juda tez (deep learning uchun 🔥)
👉 CPU:
Sekinroq
🧠 Oddiy qilib:

“Agar raketa bo‘lsa raketada yur, bo‘lmasa velosipedda yur” 😄
🏗 2. Modelni device ga o‘tkazish
model = CNN().to(device)

🧠 Nima qiladi?
👉 Modelni:
GPU ga yoki
CPU ga yuboradi
❗ MUHIM:

Agar model GPUda bo‘lsa:
👉 data ham GPUda bo‘lishi kerak

Shuning uchun trainingda yozamiz:

images, labels = images.to(device), labels.to(device)
🎯 3. Loss function
criterion = nn.CrossEntropyLoss()
🧠 Nima bu?

👉 Model qanchalik xato qilayotganini o‘lchaydi
📌 Qanay ishlaydi?
Model chiqishi: [2.1, 0.5, 3.2, ...] (10 ta son)
Haqiqiy javob: 3

👉 Loss:

noto‘g‘ri bo‘lsa → katta
to‘g‘ri bo‘lsa → kichik
❗ MUHIM:
👉 CrossEntropyLoss ichida:

Softmax + log + loss bor
👉 Shuning uchun:
modelda Softmax yozmaymiz

🚀 4. Optimizer (o‘rgatuvchi)
optimizer = optim.Adam(model.parameters(), lr=0.0 01)
🧠 Nima qiladi?
👉 Modelni o‘rgatadi:
weightlarni yangilaydi

🔍 Parametrlar:
🔹 model.parameters()
👉 Qaysi narsalarni o‘rganadi?
barcha weight va bias
🔹 lr=0.001 (learning rate)

👉 Qadam kattaligi:
Katta bo‘lsa → tez, lekin xato bo‘lishi mumkin
Kichik bo‘lsa → sekin, lekin aniq
🧠 Adam nima?
👉 Bu eng aqlli optimizerlardan biri:
SGD ga qaraganda yaxshi
O‘zi learning rate ni moslashtiradi

device = torch.device(...)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
🧠 Ichida nima bo‘ladi?

👉 torch.cuda.is_available():

PyTorch tekshiradi:
GPU bormi?
CUDA driver ishlayaptimi?

👉 Natija:

True → "cuda"
False → "cpu"
📌 Bu nimaga olib keladi?
device = "cuda" # yoki "cpu"

👉 Endi siz barcha hisoblarni shu joyda qilasiz

🏗 2. model = CNN().to(device)
model = CNN().to(device)
🧠 Ichida nima bo‘ladi?

👉 Model ichidagi barcha:

weightlar
biaslar

👉 GPU xotirasiga (yoki CPUga) ko‘chadi

🔥 Muhim:
Agar model GPUda bo‘lsa:
images = images.to(device)

👉 bo‘lmasa xato:
❌ Expected all tensors to be on same device
🎯 3. criterion = nn.CrossEntropyLoss()
🧠 Bu aslida 2 ta narsaning kombinatsiyasi:
👉 1. Softmax
👉 2. Negative Log Likelihood

1. model.eval()
   model.eval()
   Nima bo‘ladi?

👉 Model test rejimga o‘tadi

❗ Nega kerak?

Ba’zi layerlar boshqacha ishlaydi:

Dropout → o‘chadi
BatchNorm → o‘rtacha qiymat ishlatadi

📌 Oddiy qilib:

“Endi model o‘rganmaydi, faqat ishlaydi”

🔢 2. Boshlang‘ich o‘zgaruvchilar
correct = 0
total = 0

👉 correct → nechta to‘g‘ri topdi
👉 total → jami nechta rasm ko‘rdi

🚫 3. Gradientni o‘chiramiz
with torch.no_grad():
🧠 Nima uchun?

👉 Testda:

gradient kerak emas
xotira tejaydi
tezroq ishlaydi

📌 Trainingda bor edi, testda yo‘q

🔁 4. Dataset bo‘ylab yurish
for images, labels in test_loader:

👉 Har safar:

images → rasm batch (masalan 64 ta)
labels → to‘g‘ri javoblar
⚙️ 5. Device ga o‘tkazish
images, labels = images.to(device), labels.to(device)

👉 Model qayerda bo‘lsa:

data ham o‘sha yerda bo‘lishi kerak
🧠 6. Modeldan output olish
outputs = model(images)

👉 Natija:

[ [2.1, 0.3, ..., 1.5], # 1-rasm
[0.2, 3.5, ..., 0.1], # 2-rasm
... ]

👉 Har rasm uchun 10 ta son (logits)

🎯 7. Eng katta qiymatni olish
\_, predicted = torch.max(outputs, 1)
🧠 Nima bo‘ladi?

👉 Har qatordan:

eng katta qiymatni topadi
uning indeksini oladi
🔢 Misol:
[0.2, 3.5, 1.0] → class = 1

👉 predicted = [1, ...]
📊 8. Jami sonni hisoblash
total += labels.size(0)

👉 Batchda nechta rasm bo‘lsa:
shuni qo‘shadi

✅ 9. To‘g‘ri javoblarni hisoblash
correct += (predicted == labels).sum().item()
🧠 Bu eng muhim joy

1. Solishtiradi:
   predicted == labels
   👉 natija:
   [True, False, True, True]
2. Sanaydi:
   sum() → 3

👉 3 ta to‘g‘ri 3. .item()
👉 tensor → oddiy son qiladi
🎯 10. Accuracy hisoblash
accuracy = 100 \* correct / total
