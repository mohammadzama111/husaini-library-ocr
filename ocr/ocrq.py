"""OCR quality gate for Arabic-script pages (Urdu/Persian/Arabic).

Metric: share of word tokens that are very common function words (stop rate). Real prose in these
languages has a high stop rate; OCR junk (broken letter fragments) has a low one. No external
vocabulary is used, so it cannot be polluted by bad text layers. Thresholds are calibrated from the
pilot run (see results.json and samples.txt in the PRIVATE HF dataset under pilot/)."""
import os, re, unicodedata

def norm(s):
    s = unicodedata.normalize('NFKC', s)
    s = re.sub('[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]', '', s)
    s = re.sub('[أإآٱ]', 'ا', s).replace('ى', 'ي').replace('ة', 'ه').replace('ۀ', 'ه')
    return s.replace('ک', 'ك').replace('ی', 'ي').replace('ہ', 'ه').replace('ھ', 'ه')

_STOP = """اور کی کے کا کو سے میں نے پر ہے ہیں تھا تھی تھے ہو ہوا ہوئی ہوئے وہ یہ اس ان کہ جو جس جب تو بھی ہی بہت ایک
دو تین کر کرنا کرتے کیا گیا گئی گئے لیے لئے ساتھ بعد پھر ہم تم آپ نہیں نہ اگر لیکن مگر یا ہر کوئی کچھ سب تک پاس دیا دی
دیے لیا لی ہوتا ہوتی ہوتے رہا رہی رہے سکتا سکتی سکتے چاہیے چاہئے ہوں از در به که را این آن است بود شد کرد باشد هم تا
با بر خدا علیہ السلام رسول امام حضرت صلی اللہ تعالی من في على إلى عن ما لا هذا هذه الذي""".split()
STOP = {norm(w) for w in _STOP}

def score(text):
    """(stop rate, token count) over Arabic-script word tokens."""
    toks = [norm(w) for w in re.findall(r'[\u0600-\u06FF]+', text)]
    if not toks:
        return 0.0, 0
    return sum(1 for t in toks if t in STOP) / len(toks), len(toks)

PAGE_MIN = float(os.environ.get('PAGE_MIN', '0.20'))   # provisional, calibrate after pilot
PAGE_MIN_TOKENS = 25
BOOK_MIN = float(os.environ.get('BOOK_MIN', '0.60'))   # share of sampled pages that must pass

def page_ok(text):
    s, n = score(text)
    return (s >= PAGE_MIN and n >= PAGE_MIN_TOKENS), s, n
