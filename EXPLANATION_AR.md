# شرح مشروع كشف التعب والنعاس (Fatigue Detection System)

## نظرة عامة
هذا المشروع نظام **كشف التعب والنعاس في الوقت الفعلي** للسائقين، يستخدم **الرؤية الحاسوبية** و**التعلم الآلي**. يلتقط الفيديو من كاميرا الويب، يكتشف الوجه والعينين، يحسب نسبة العين (EAR)، ويستخدم نموذج SVM مدرب مسبقاً للتنبؤ بالتعب.

---

## 1. تحليل الملفات البرمجية (Python)

### `projet.py` — البرنامج الرئيسي
**الحجم:** 4.3 KB | **الأسطر:** 141 سطر

#### الدوال والكلاسات:

| الدالة | الوصف |
|----------|-------|
| `play_audio(file_path)` | تشغيل ملف صوتي عبر Windows MCI API (`winmm.dll`). يعمل فقط على **Windows**. |
| `stop_audio()` | إيقاف الصوت المفتوح. |
| `eye_aspect_ratio(eye)` | حساب نسبة العين (EAR) باستخدام المسافات الإقليدية بين 6 نقاط:<br>`EAR = (|p2-p6| + |p3-p5|) / (2 × |p1-p4|)` |
| `predict_fatigue(frame)` | **دالة غير مستخدمة** في الكود الحالي. تأخذ إطاراً، تصغيره لـ 64×64، تسطيحه (flatten)، تطبيع المقياس (StandardScaler)، وتعيد تنبؤ نموذج SVM. |

#### تدفق البرنامج الرئيسي:
```
1. تحميل النماذج:
   - model = load("detectefatigue.pkl")     ← SVM classifier
   - scaler = load("scale.pkl")             ← StandardScaler
   - yolo = YOLO("yolov8n.pt")              ← كشف الأشخاص
   - detector = dlib.get_frontal_face_detector()
   - predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

2. تهيئة المتغيرات:
   - EAR_THRESHOLD = 0.25       ← عتبة إغلاق العين
   - TIME_THRESHOLD = 3 sec     ← مدة الاستمرار للإنذار
   - audio_cooldown = 5 sec     ← فترة تبريد الصوت
   - start_time, is_playing, last_audio_time, fatigue_score

3. حلقة لا نهائية (while True):
   أ. قراءة إطار من الكاميرا (cv2.VideoCapture)
   ب. تشغيل YOLOv8n لاكتشاف الأشخاص (class 0 = person)
   ج. لكل شخص مكتشف:
      i. قص منطقة الوجه (face_roi)
      ii. تحويل للرمادي + كشف الوجه بـ dlib
      iii. استخراج 68 نقطة مرجعية (landmarks)
      iv. حساب EAR للعينين اليمنى واليسرى → متوسط EAR
      v. منطق التعب:
         - إذا EAR < 0.25: بدء/استمرار عداد الوقت، زيادة fatigue_score
         - إذا استمر > 3 ثواني: عرض "ALERT!" + تشغيل audoi.mp3
         - وإلا: إعادة تعيين، تقليل score، إيقاف الصوت
   د. عرض الحالة والنتيجة على الإطار (cv2.putText)
   هـ. عرض النافذة (cv2.imshow)
   و. الخروج عند ضغط ESC
```

---

### `deletzip.py` — سكريبت فك الضغط
**الحجم:** 265 بايت | **الأسطر:** 10 أسطر

```python
import bz2
zipfile = 'shape_predictor_68_face_landmarks.dat (7).bz2'
newfile = 'shape_predictor_68_face_landmarks.dat'
with bz2.open(zipfile, 'rb') as f:
    data = f.read()
    with open(newfile, 'wb') as out:
        out.write(data)
print("Terminer")
```

**الغرض:** فك ضغط ملف `shape_predictor_68_face_landmarks.dat` من صيغة `.bz2`.
**مشكلة:** الملف المصدر `'shape_predictor_68_face_landmarks.dat (7).bz2'` **غير موجود** في المجلد. الملف الهدف موجود بالفعل (96 MB) كملف عادي.

---

## 2. تحليل ملفات البيانات والنماذج

| الملف | الحجم | النوع | الدور |
|-------|-------|-------|-------|
| `detectefatigue.pkl` | 167 MB | `sklearn.svm.SVC` (joblib) | **نموذج SVM** للنبؤ بالتعب. نواة RBF، C=10، gamma='scale'، n_features_in_=16384 |
| `scale.pkl` | 385 KB | `sklearn.preprocessing.StandardScaler` | **مقياس التوحيد**. n_features_in_=16384 (mean_، var_، scale_ arrays) |
| `yolov8n.pt` | 6.3 MB | أرشيف ZIP (Ultralytics) | **نموذج YOLOv8-nano** لكشف الأشخاص (class 0) |
| `shape_predictor_68_face_landmarks.dat` | 96 MB | بيانات dlib الثنائية | **متنبئ النقاط المرجعية** (68 نقطة للوجه) |
| `audoi.mp3` | 56 KB | MP3، 44.1 kHz، أحادي، 256 kbps، **1.75 ثانية** | **صوت الإنذار** عند اكتشاف التعب |
| `presentation.pptx` | 592 KB | PowerPoint 2007+ | **عرض تقديمي** للمشروع (13 شريحة) |
| `yolov8n/` | مجلد | ملفات نموذج YOLO المفكوكة | نسخة مفكوكة من yolov8n.pt (data.pkl + tensor data) |

### تفاصيل النماذج (من تحليل pickle):

**`detectefatigue.pkl` — SVM Classifier**
```
- Kernel: RBF
- C: 10
- Gamma: 'scale' (1/n_features)
- Degree: 3
- Decision function shape: 'ovr' (one-vs-rest)
- Probability: False
- n_features_in_: 16384
- Classes_: 2 (Fatigue / Non-fatigue)
```

**`scale.pkl` — StandardScaler**
```
- with_mean: True
- with_std: True
- n_features_in_: 16384
- n_samples_seen_: عدد العينات التدريبية (مخزن كـ numpy scalar)
- mean_: مصفوفة 16384 float64
- scale_: مصفوفة 16384 float64
```

---

## 3. محتوى العرض التقديمي (presentation.pptx) — 13 شريحة

| الشريحة | العنوان | المحتوى الرئيسي |
|---------|--------|----------------|
| 1 | **MINI-PROJET · VISION PAR ORDINATEUR**<br>Détection de la Somnolence par analyse des yeux du conducteur | عنوان المشروع |
| 2 | **Plan de la présentation** | جدول المحتويات |
| 3 | **01 · Introduction & Problématique** | المقدمة والمشكلة |
| 4 | **02 · Dataset – Données d'entraînement** | مصدر: Kaggle Driver Drowsiness Dataset<br>فئتان: Fatigue / Non-fatigue<br>صور ملونة → استخراج landmarks → SVM |
| 5 | **03 · Détection – Pipeline** | خط الكشف الكامل |
| 6 | **03 · Détection – Formule EAR & 68 points** | صيغة EAR والنقاط الـ 68 |
| 7 | **تفاصيل نقاط EAR** | P1=نقطة 37، P2=38، P3=39، P4=40، P5=41، P6=42<br>`EAR = (p2−p6 + p3−p5) / 2×(p1−p4)` |
| 8 | **04 · Prédiction – Modèle SVM** | نموذج SVM للتصنيف |
| 9 | **04 · Prédiction – Matrice de Confusion** | مصفوفة الارتباك |
| 10 | **04 · Prédiction – Courbe ROC (SVM)** | منحنى ROC |
| 11 | **05 · Évaluation & Conclusion** | النتائج: **82.73% Accuracy**، Precision=0.83، Recall/F1=0.83 |
| 12 | **05 · Conclusion** | الخلاصة |
| 13 | **Merci pour votre attention** | شكر وختام |

---

## 4. خرائط الملفات ودورها في المشروع

```
projet_vision_detection/
├── projet.py                    ← البرنامج الرئيسي (التشغيل الفعلي)
├── deletzip.py                  ← سكريبت مساعد (فك ضغط، غير مستخدم حالياً)
├── detectefatigue.pkl           ← نموذج SVM (المقلب الأساسي للتعب)
├── scale.pkl                    ← StandardScaler (تطبيع المدخلات لـ SVM)
├── yolov8n.pt                   ← نموذج YOLOv8n (كشف الأشخاص)
├── yolov8n/                     ← نفس النموذج بصيغة مجلد (مكرر)
├── shape_predictor_68_face_landmarks.dat  ← نقاط الوجه الـ 68 (dlib)
├── audoi.mp3                    ← صوت التنبيه (1.75 ث)
├── presentation.pptx            ← عرض تقديمي توثيقي
```

---

## 5. الأخطاء والمشاكل المكتشفة

### 🔴 حرجة (Critical Bugs)

| # | المشكلة | الموقع | التأثير | الحل المقترح |
|---|----------|--------|--------|------------|
| 1 | **عدم تطابق عدد الميزات (Feature Mismatch)** | `predict_fatigue()` vs `scale.pkl` / `detectefatigue.pkl` | النموذج يتوقع **16384 ميزة** (64×64×4)، لكن `cv2.resize(frame,(64,64)).flatten()` على صورة BGR يعطي **12288** (64×64×3). سيؤدي لخطأ `ValueError` عند الاستدعاء. | تغيير `resize` إلى `(64,64,4)` أو تحويل للصيغة RGBA، أو إعادة تدريب النموذج على 12288 ميزة. |
| 2 | **`predict_fatigue()` غير مستخدمة أبداً** | `projet.py` الأسطر 29-33 | الدالة معرفة لكن لم يتم استدعاؤها في الحلقة الرئيسية. منطق التعب يعتمد فقط على EAR threshold. | إما دمجها في الحلقة، أو إزالتها إذا غير مطلوبة. |
| 3 | **كود الصوت يعمل فقط على Windows** | `play_audio()`، `stop_audio()` يستخدم `ctypes.windll.winmm` | سيفشل على Linux/macOS بخطأ `AttributeError`. | استخدام مكتبة عابرة للمنصات مثل `pygame`، `playsound`، أو `simpleaudio`. |

### 🟡 متوسطة (Warnings)

| # | المشكلة | الموقع | ملاحظات |
|---|----------|--------|--------|
| 4 | **خطأ إملائي في اسم ملف الصوت** | `play_audio("audoi.mp3")` | الاسم الصحيح `audio.mp3` لكن الملف موجود كـ `audoi.mp3` — يعمل لكن مربك. |
| 5 | **ملف `.bz2` المصدر مفقود** | `deletzip.py` السطر 3 | الملف `shape_predictor_68_face_landmarks.dat (7).bz2` غير موجود. الملف الهدف موجود مسبقاً. |
| 6 | **مجلد `yolov8n/` مكرر** | نظام الملفات | نفس محتويات `yolov8n.pt` مفكوكة. يستهلك ~128 MB إضافياً. |
| 7 | **لا يوجد معالجة لعدم اكتشاف وجه** | الحلقة الرئيسية | إذا `faces` فارغ، لا يتم تحديث `fatigue_status` — قد يعرض حالة قديمة. |
| 8 | **`fatigue_score` يزداد بلا سقف** | السطر 98 | يزداد `+=1` كل إطار عند EAR منخفض، لا يوجد حد أقصى. قد يفيض نظرياً. |
| 9 | **لا يوجد `cap.isOpened()` check** | السطر 46 | إذا الكاميرا غير متاحة، الحلقة ستفشل صامتاً. |

### 🟢 تحسينات مقترحة (Enhancements)

| # | الاقتراح | السبب |
|---|-----------|-------|
| 10 | إضافة `try/except` حول `predictor(gray, face)` | قد يفشل dlib على صور صغيرة أو ضبابية. |
| 11 | استخدام `cv2.CAP_ANY` بدلاً من `cv2.CAP_DSHOW` | `CAP_DSHOW` خاص بـ Windows DirectShow. |
| 12 | إضافة خيار سطر أوامر لمسار النماذج | لتجنب المسارات المطلقة/النسبية الثابتة. |
| 13 | حفظ إعدادات (EAR_THRESHOLD، TIME_THRESHOLD) في ملف config | لتسهيل الضبط دون تعديل الكود. |
| 14 | تنظيف `yolov8n/` أو `yolov8n.pt` (الاحتفاظ بواحد) | توفير مساحة قرص. |

---

## 6. خلاصة

**المشروع يعمل كنموذج أولي** لكشف نعاس السائق باستخدام:
1. **YOLOv8n** → كشف الشخص/الوجه
2. **dlib 68 landmarks** → استخراج هندسة العين
3. **EAR threshold** → منطق قاعدة بسيط للتعب (المستخدم فعلياً)
4. **SVM + StandardScaler** → نموذج تعلم آلي **موجود لكن غير مدمج** (بسبب bug عدم تطابق الميزات)

**للتشغيل الناجح:** يجب إصلاح bug #1 (تطابق الميزات) و bug #3 (الصوت عابر للمنصات)، وتفعيل `predict_fatigue()` في الحلقة الرئيسية إذا كان مطلوباً.

---

*تم التحليل بتاريخ 2026-12-18*