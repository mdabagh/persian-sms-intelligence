# Persian SMS Intelligence

مدل آفلاین پیامک فارسی برای تشخیص نوع پیام و تبلیغاتی بودن آن روی CPU. قواعد محلی موضوع، برند، محصول و جزئیات پیشنهاد را استخراج می‌کنند. با دادن فهرست علایق می‌توان موضوع‌های پیام را با علایق کاربر تطبیق داد.

## دانلود و اجرای مدل آموزش‌دیده

بستهٔ مدل شامل وزن‌ها، اسکریپت اجرا و راهنماست. [دانلود ZIP مدل v0.1.0](https://github.com/mdabagh/persian-sms-intelligence/releases/download/v0.1.0/persian-sms-intelligence-model-v0.1.0.zip) · [صفحهٔ پیش‌انتشار](https://github.com/mdabagh/persian-sms-intelligence/releases/tag/v0.1.0)

ZIP را استخراج کنید و با Python 3 از همان پوشه اجرا کنید. بعد از نصب NumPy، پیش‌بینی آفلاین است.

```powershell
python -m pip install numpy
python sms_model.py predict --model model --text "تخفیف ویژه لپ تاب ایسوس، ۳۰٪ تخفیف با کد ASUS30 تا ۲۰ اسفند" --interests technology.laptop
```

`--interests` اختیاری است. در این مثال مدل پیام را تبلیغاتی تشخیص می‌دهد، موضوع `technology.laptop` را پیدا می‌کند و درصد تخفیف، کد `ASUS30` و مهلت «۲۰ اسفند» را استخراج می‌کند.

مدل عمومی از صفر و با ۲۹۴ پیام کاملاً ساختگی در ۲۱ دسته آموزش دیده است. در مجموعهٔ تست ساختگی، نوع ۵۷ پیام از ۶۳ پیام را درست تشخیص داد و ۹ تبلیغ از ۱۵ تبلیغ را پیدا کرد. گزارش کامل در `model/evaluation.json` داخل ZIP است. این اعداد عملکرد همین مجموعهٔ آزمایشی را نشان می‌دهند.

## نمونهٔ آموزش با سورس مخزن

اسکریپت `make_demo_data.py` برای نمایش فرایند آموزش و تست، ۱۲ پیام ساختگی دربارهٔ لوازم‌التحریر می‌سازد. این مثال دو دستهٔ «تخفیف» و «ارسال سفارش» را پوشش می‌دهد.

```powershell
python -m pip install numpy
python make_demo_data.py
python sms_model.py train --data demo-training.zip --out model-demo
python sms_model.py predict --model model-demo --text "تخفیف ویژه دفتر نقاشی"
```

برای بازتولید وزن‌های نسخهٔ عمومی، دستورهای بخش «بازتولید وزن‌ها» در README داخل ZIP را اجرا کنید.

## خواندن کد و خروجی

| فایل | کاربرد |
|---|---|
| `sms_model.py` | توابع `train` و `predict`، آماده‌سازی متن و تولید خروجی JSON |
| `sms_details.py` | استخراج جزئیات از متن و تطبیق با علایق |
| `topic_rules.json` | الگوهای عمومی تشخیص موضوع |
| `make_demo_data.py` | ساخت دادهٔ نمایشی از جمله‌های نوشته‌شده در همین فایل |

`messageType` نوع اصلی پیام و `isPromotion` تصمیم تبلیغاتی بودن است. `promotionScore` امتیاز تبلیغاتی بودن است. `topics` و `topicEvidence` موضوع‌ها و عبارت‌های منطبق را نشان می‌دهند. `entities` و `extractedData` شامل اطلاعاتی هستند که قواعد محلی از متن شناسایی کرده‌اند. بخش `security` فعلاً وضعیت `not_assessed` را برمی‌گرداند.

## آموزش با دادهٔ دیگر

گزینهٔ `--data` یک ZIP با سه فایل `train.jsonl`، `validation.jsonl` و `test.jsonl` در ریشه می‌گیرد. هر خط یک شیء JSON با فیلدهای `text`، `messageType` و `typeLossWeight` است. پیشوند `promotion.` در برچسب نوع پیام نشان‌دهندهٔ نمونهٔ تبلیغاتی است. برای انتشار وزن‌های مدل جدید، از ابتدا آن را با دادهٔ مناسب انتشار آموزش دهید.
