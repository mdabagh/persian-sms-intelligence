"""Extract explicit SMS details locally. Missing scalar offer details are null."""
import re
import unicodedata
from decimal import Decimal


TRANSLATE = str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يك', '01234567890123456789یک')
SCALES = {'هزار': 1000, 'میلیون': 1000000, 'میلیارد': 1000000000}
AMOUNT = re.compile(
    r'(?<![\w٫.])(\d+(?:[,٬،]\d{3})*(?:[.٫]\d+)?)\s*'
    r'(هزار|میلیون|میلیارد)?\s*(تومان|تومن|ریال)(?!\w)'
)
PERCENT = r'(?<![\d٫.])(\d{1,3}(?:[.٫]\d+)?)\s*(?:[%٪]|درصد)'
DISCOUNT = r'(?:تخفیف|حراج|discount|off)(?!\w)'
OFFER_PERCENT = re.compile(
    PERCENT + r'\s*(?:تخفیف(?:ی)?|حراج|off)(?!\w)|'
    + DISCOUNT + r'[\s:：]*(?:(?:ویژه|تا سقف|تا|معادل|به میزان|اضافی)\s+)*' + PERCENT,
    re.I,
)
MONTH = r'فروردین|اردیبهشت|خرداد|تیر|مرداد|شهریور|مهر|آبان|آذر|دی|بهمن|اسفند'
DATE = rf'(?:\b(?:1[34]\d{{2}}|20\d{{2}})[/-]\d{{1,2}}[/-]\d{{1,2}}\b|\b\d{{1,2}}\s+(?:{MONTH})(?:\s+1[34]\d{{2}})?\b)'
DEADLINE = re.compile(
    rf'(?:معتبر\s+تا|مهلت(?:\s+استفاده)?\s*[:：]|تا)\s*(?:تاریخ\s+)?'
    rf'((?:پایان\s+)?(?:{DATE}|امشب|امروز|فردا(?:\s+شب)?|جمعه)|پایان هفته|آخر هفته)(?!\w)'
)
URL_TAIL = r'[^\s<>«»،؛؟]*'
URL = re.compile(
    r'(?:https?://|www\.)[^\s<>«»،؛؟]+'
    r'|(?<![@\w.-])(?:[a-z0-9-]+\.)+(?:ir|com|net|org|io|app|me|co)'
    r'(?![\w-])(?:[/?#]' + URL_TAIL + r')?', re.I,
)
PHONE = re.compile(r'(?<!\d)(?:(?:\+98|0098|0)[ -]?9(?:[ -]?\d){9}|0[1-8]\d(?:[ -]?\d){8})(?!\d)')
OTP_MARKER = r'(?:کد\s*(?:ورود|تایید|تأیید|احراز هویت|فعال\s*سازی|یک\s*بار\s*مصرف)|رمز\s*(?:ورود|پویا|یک\s*بار\s*مصرف)|verification code|login code|otp)'
OTP = re.compile(
    OTP_MARKER + r'(?:\s+(?:شما|is|برابر|است)){0,2}\s*[:：-]?\s*\d{4,8}\b|'
    r'\b\d{4,8}\s*[:：-]?\s*' + OTP_MARKER, re.I,
)
COUPON = re.compile(
    r'(?P<label>کد\s*(?:تخفیف|هدیه)|کوپن|با\s+کد|coupon(?:\s+code)?)\s*[:：-]?\s*'
    r'(?P<code>[A-Za-z0-9][A-Za-z0-9_-]{1,39})(?![\w%-])', re.I,
)
PRODUCTS = {
    'لپ‌تاپ': r'ل[پب]\s*تا[پب]|laptops?|نوت\s*بوک', 'گوشی': r'گوشی|تلفن همراه|smartphone',
    'تبلت': r'تبلت|tablet', 'کفش': r'کفش|کتانی', 'سیم‌کارت': r'سیم\s*کارت', 'بسته اینترنت': r'بسته اینترنت',
}
BRANDS = {
    'ایسوس': r'ایسوس|اسوس|asus', 'لنوو': r'لنوو|lenovo', 'اچ‌پی': r'اچ\s*پی|hp',
    'اپل': r'اپل|apple', 'سامسونگ': r'سامسونگ|samsung', 'شیائومی': r'شیائومی|xiaomi',
    'ایسر': r'ایسر|acer', 'دیجی‌کالا': r'دیجی\s*کالا', 'ایرانسل': r'ایرانسل', 'همراه اول': r'همراه اول',
    'اسنپ': r'اسنپ', 'تپسی': r'تپسی',
}
ORGS = {
    'بانک ملی': r'بانک ملی(?: ایران)?', 'بانک ملت': r'بانک ملت', 'بانک پاسارگاد': r'بانک پاسارگاد',
    'بانک اقتصادنوین': r'بانک اقتصاد\s*نوین', 'سازمان تأمین اجتماعی': r'سازمان ت[اأ]مین اجتماعی',
}
CITIES = {city: city for city in ('تهران', 'مشهد', 'اصفهان', 'کرج', 'شیراز', 'اهواز', 'تبریز', 'قم', 'رشت', 'یزد', 'کرمان')}


def named_terms(text, terms):
    return [name for name, pattern in terms.items()
            if re.search(r'(?<!\w)(?:' + pattern + r')(?:\s*های?)?(?!\w)', text, re.I)]


def only_value(items):
    values = set(items)
    return values.pop() if len(values) == 1 else None


def extract_amounts(text):
    amounts = []
    for number, scale, unit in AMOUNT.findall(text):
        digits = re.sub('[,٬،]', '', number).replace('٫', '.')
        value = Decimal(digits) * SCALES.get(scale, 1)
        amounts.append({'value': int(value) if value == int(value) else float(value),
                        'unit': 'ریال' if unit == 'ریال' else 'تومان'})
    return amounts


def infer_intent(message_type, promotion):
    if promotion or message_type.startswith('promotion.'):
        invitation = message_type.endswith(('.survey', '.event', '.referral'))
        return ['advertise', 'invite_response' if invitation else 'encourage_purchase']
    if message_type.startswith('authentication.otp.'):
        return ['verify_identity']
    if message_type.startswith('security.alert.'):
        return ['warn']
    if message_type.endswith(('.reminder', '.due_reminder', '.overdue')):
        return ['remind']
    if message_type.startswith('personal.'):
        return ['communicate']
    return [] if message_type.startswith('unknown.') else ['inform']


def details(raw, message_type, promotion):
    urls = list(dict.fromkeys(m.group().rstrip('.,،؛;:!؟?)»') for m in URL.finditer(raw)))
    text = unicodedata.normalize('NFKC', URL.sub(' ', raw)).translate(TRANSLATE).replace('\u200c', ' ')
    text = re.sub(r'[\u064b-\u0652ـ]', '', text)
    amounts = extract_amounts(text)
    phones = list(dict.fromkeys(re.sub('[ -]', '', m.group()) for m in PHONE.finditer(text)))
    dates = list(dict.fromkeys(m.group() for m in re.finditer(DATE, text)))
    percents = [float((m[1] or m[2]).replace('٫', '.')) for m in OFFER_PERCENT.finditer(text)]
    codes = []
    for match in COUPON.finditer(text):
        if match['label'].startswith('با') and not re.search(r'تخفیف|خرید|حراج|هدیه|کوپن|discount|sale', text, re.I):
            continue
        if match['code'].isdigit() and re.match(r'\s*(?:[%٪]|درصد|تومان|تومن|هزار|ریال)', text[match.end():]):
            continue
        codes.append(match['code'])
    return {
        'intent': infer_intent(message_type, promotion),
        'entities': {
            'brands': named_terms(text, BRANDS), 'products': named_terms(text, PRODUCTS),
            'organizations': named_terms(text, ORGS), 'locations': named_terms(text, CITIES),
        },
        'attributes': {
            'hasLink': bool(urls), 'hasPhoneNumber': bool(phones), 'hasOtp': bool(OTP.search(text)),
            'hasFinancialInfo': bool(amounts or re.search(r'شماره کارت|شماره حساب|شماره شبا|موجودی حساب|برداشت از حساب|واریز به حساب', text)),
        },
        'extractedData': {
            'amounts': amounts, 'dates': dates, 'urls': urls, 'phoneNumbers': phones,
            'discountPercent': only_value(value for value in percents if value <= 100),
            'couponCode': only_value(codes), 'validUntil': only_value(m[1] for m in DEADLINE.finditer(text)),
        },
        'security': {'assessmentStatus': 'not_assessed', 'riskLevel': 'unknown', 'riskSignals': [], 'securityEvidence': []},
    }


def match_preferences(result, preferences):
    interests = {item.strip() for item in preferences if item.strip()}
    matched = [topic for topic in result['topics']
               if any(topic == value or topic.startswith(value + '.') for value in interests)]
    return {'isRelevant': bool(matched), 'matchedTopics': matched}
