# دليل تشغيل PilotShield على VM جديدة

نفّذ الخطوات بالترتيب. عند كل علامة 📸 خذ لقطة شاشة كاملة وواضحة واحفظها بالاسم المذكور.

## 1. إنشاء الـ VM
- Ubuntu 24.04 LTS Desktop، اسمها `PilotShield`
- معالج: 4 أنوية (2 تكفي)، ذاكرة: 4 GB أو أكثر، قرص: 30 GB
- الشبكة: NAT

## 2. تثبيت Docker
```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 unzip openssl
sudo usermod -aG docker $USER
```
أعد تشغيل الـ VM، ثم تأكد:
```bash
docker run --rm hello-world
docker compose version
```

## 3. تشغيل المختبر
انقل `PilotShield.zip` إلى مجلد Home، ثم:
```bash
cd ~ && unzip PilotShield.zip && cd PilotShield/Code
bash start.sh
docker compose ps
```
يجب أن ترى 5 حاويات بحالة Up: alice و bob و eve و air و console.

📸 **S1**: مخرجات `docker compose ps`

## 4. الاختبارات
```bash
docker compose run --rm tests
```
المتوقع: `23 passed`.

📸 **S2**: نتيجة الاختبارات

## 5. العرض الحي
افتح Firefox داخل الـ VM على http://localhost:8080

1. اتركه 15 ثانية بدون هجوم. الجهتان 100%.
   📸 **S3**: الوصلة سليمة
2. اضغط **Pilot spoofing** وانتظر 12 ثانية. المستقبل العادي قرابة 0% وPilotShield قرابة 100%.
   📸 **S4**: أهم لقطة في المشروع
3. اضغط **Wideband** وانتظر 12 ثانية.
   📸 **S5**: التشويش على كامل النطاق

## 6. سجل Bob والتنبيه المشروح
```bash
bash attack.sh pilot_spoof 0
sleep 5
docker compose logs --no-log-prefix --tail 4 bob
```
📸 **S6**: التنبيه يشرح نوع الهجوم والدليل والإجراء

## 7. إثبات أن Eve لا تملك المفتاح
```bash
docker compose exec alice ls /run/secrets
docker compose exec eve ls /run/secrets
bash attack.sh none
```
المتوقع: عند alice يظهر `pilot_key`، وعند eve تظهر رسالة `No such file or directory`.

📸 **S7**: الفرق بين alice و eve

## 8. إعادة التجارب (اختياري)
النتائج الكاملة موجودة في `Results/`. لإعادة نسخة سريعة (دقائق قليلة):
```bash
docker compose run --rm experiments python experiments/run.py --quick
```
النسخة الكاملة تحتاج نحو ساعة:
```bash
docker compose run --rm experiments
```

## إيقاف المختبر
```bash
docker compose down
```
بعد انتهائك خذ Snapshot للـ VM باسم `project-done`.

## إذا ظهرت مشكلة
| المشكلة | الحل |
|---|---|
| `permission denied ... docker.sock` | أعد تشغيل الـ VM بعد أمر `usermod` |
| الصفحة لا تفتح | `docker compose ps` ثم `docker compose logs console` |
| `port is already allocated` | برنامج آخر يستخدم 8080؛ غيّر `8080:8080` إلى `8081:8080` في `docker-compose.yml` وافتح 8081 |
| فشل تنزيل الصورة | تأكد من الإنترنت داخل الـ VM ثم أعد `bash start.sh` |
