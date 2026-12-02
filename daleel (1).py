"""
Daleel (دليل) — مساعد خدمات الموظفين
Employee-services assistant: one self-contained module, no third-party dependencies.

Pipeline (one message in, one structured reply out):
    1. Extract   : message -> {employee_id, date, request_type, urgent}
    2. Validate  : strict schema + repair loop (capped) + human queue
    3. Route     : personal data / action  -> HR tool (with retry + backoff)
                   policy question         -> hybrid retrieval + cited answer
                   anything else           -> polite refusal
    4. Verify    : citation checker (exists / given / in force / numbers supported)
    5. Escalate  : failures go to a priority human queue (urgent first)

The "model" is pluggable: by default a rule-based extractor and a scripted answerer
run offline, so everything works without an API key. Pass `extract_fn` / `llm_fn`
to plug a real LLM in.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

__version__ = "1.0.0"
PROJECT_NAME = "Daleel"

# ============================================================================
# 1. Arabic text utilities
# ============================================================================
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalise(text: str) -> str:
    """Unify Arabic spelling so 'الإِجَازَةُ' and 'اجازه' match."""
    text = re.sub(r"[\u064B-\u0652ـ]", "", text)          # diacritics + tatweel
    text = re.sub("[أإآ]", "ا", text)                      # hamza forms
    text = text.replace("ة", "ه").replace("ى", "ي")        # taa marbuta / alef maqsura
    return text.translate(_AR_DIGITS).lower()              # Arabic digits -> 0-9


_RAW_STOP = {
    "كم", "ما", "ماذا", "متى", "كيف", "هل", "في", "من", "على", "الى", "عن", "لي",
    "انا", "لازم", "وش", "هو", "هي", "ابي", "اللي", "عشان", "اقدر",
    "the", "a", "an", "is", "are", "do", "does", "i", "to", "for", "can", "how",
    "many", "what", "when", "my",
    "يوم", "يوما", "ايام",          # appear in almost every policy: carry no topic signal
}
STOP = {normalise(w) for w in _RAW_STOP}

# Dialect / vocabulary gaps between how employees write and how policies are worded.
SYNONYMS_TOKENS = {
    "ضيف": "زائر", "ضيفي": "زائر", "ضيوف": "زائر", "ضيفه": "زائر",
    "احجزه": "حجز", "احجز": "حجز", "استاذن": "استئذان", "استئذن": "استئذان",
}


def tokens(text: str) -> list[str]:
    """Normalise, drop stop words, strip the definite article 'ال'."""
    words = re.findall(r"\w+", normalise(text))
    words = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in words]
    words = [SYNONYMS_TOKENS.get(w, w) for w in words]
    return [w for w in words if w not in STOP]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (Arabic ~2.5 chars/token, other ~4). Replace with a real
    tokenizer or the provider's `usage` field for exact numbers."""
    arabic = len(re.findall(r"[\u0600-\u06FF]", text))
    return math.ceil(arabic / 2.5 + (len(text) - arabic) / 4)


# ============================================================================
# 2. Knowledge base: pages -> chunks (with stable ids and a validity status)
# ============================================================================
PAGES = [
    {"id": "leave", "no": 1, "title": "الإجازات", "text": """
## الإجازة السنوية
يستحق الموظف 30 يوماً إجازة سنوية في السنة. يقدم الطلب عبر نظام الموارد البشرية قبل 5 أيام عمل على الأقل من بداية الإجازة، ويحتاج موافقة المدير المباشر.
## رصيد الإجازات
يمكن للموظف معرفة رصيد إجازاته المتبقي من صفحة الإجازات في النظام. يتم تحديث الرصيد في بداية كل شهر.
## الاستئذان
يمكن للموظف طلب استئذان لساعات بحد أقصى 4 ساعات في اليوم الواحد، ويرفع الطلب قبل ساعة من وقت الاستئذان.
"""},
    {"id": "salary", "no": 2, "title": "الرواتب والشهادات", "text": """
## موعد الراتب
ينزل الراتب في اليوم 27 من كل شهر، وإذا صادف إجازة رسمية ينزل في آخر يوم عمل قبلها.
## شهادة التعريف بالراتب
يمكن طلب شهادة تعريف بالراتب من النظام، وتصدر خلال يومي عمل، وتكون صالحة لمدة 30 يوماً من تاريخ الإصدار.
"""},
    {"id": "training", "no": 3, "title": "التدريب", "text": """
## طلب دورة تدريبية
يقدم طلب الدورة قبل موعدها بـ 14 يوماً على الأقل، ويشترط موافقة المدير المباشر وإدارة التدريب. يحق للموظف دورتان في السنة.
## تقييم الدورة
بعد انتهاء الدورة يرفع الموظف شهادة الحضور خلال 7 أيام، ويعبئ نموذج تقييم الدورة.
"""},
    {"id": "parking", "no": 4, "title": "المواقف", "text": """
## طلب موقف سيارة
يقدم الموظف طلب موقف سيارة عبر النظام، ويخصص الموقف حسب الأولوية وتوفر المواقف. يبقى الموقف المخصص صالحاً لسنة واحدة ويجدد سنوياً.
## مواقف الزوار
يمكن للموظف حجز موقف لزائر قبل يوم عمل واحد، ويكون الحجز لمدة يوم واحد فقط.
"""},
]

# An OLD version of a policy that was replaced. Illustrative: it shows why a
# retriever must be able to exclude superseded pages (answers must not cite them).
LEGACY_CHUNKS = [{
    "id": "P5.1", "ref": "salary_v1#شهادة التعريف بالراتب", "status": "superseded",
    "text": "## شهادة التعريف بالراتب\nتصدر شهادة التعريف بالراتب وتكون مدة صلاحية "
            "الشهادة 90 يوماً من تاريخ الإصدار، وتصدر خلال 5 أيام عمل.",
}]


def chunk_by_section(pages: list[dict]) -> list[dict]:
    """One chunk per '## ' section, with ref 'page#heading' and id 'P<page>.<n>'."""
    chunks = []
    for p in pages:
        n = 0
        for part in re.split(r"(?m)^(?=## )", p["text"]):
            part = part.strip()
            if not part.startswith("## "):
                continue
            n += 1
            heading = part.split("\n", 1)[0][3:].strip()
            chunks.append({"id": f"P{p['no']}.{n}", "ref": f"{p['id']}#{heading}",
                           "text": part, "status": "in force"})
    return chunks


def chunk_fixed(pages: list[dict], size: int = 300, overlap: int = 50) -> list[dict]:
    """Fixed windows with overlap (kept for comparison with section chunking)."""
    chunks, step = [], size - overlap
    for p in pages:
        text = p["text"].strip()
        for start in range(0, len(text), step):
            piece = text[start:start + size]
            if piece.strip():
                ref = f"{p['id']}@{start}"
                chunks.append({"id": ref, "ref": ref, "text": piece, "status": "in force"})
            if start + size >= len(text):
                break
    return chunks


def knowledge_base() -> list[dict]:
    return chunk_by_section(PAGES) + copy.deepcopy(LEGACY_CHUNKS)


# ============================================================================
# 3. Search: BM25 + char-n-gram vectors + Reciprocal Rank Fusion (pure Python)
# ============================================================================
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / self.n) if self.n else 0.0
        self.df = Counter(t for d in docs for t in set(d))

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log((self.n - n + 0.5) / (n + 0.5) + 1)

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in query:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            out.append(s)
        return out


def _char_ngrams(text: str, lo: int = 2, hi: int = 4) -> list[str]:
    grams = []
    for w in re.findall(r"\w+", normalise(text)):
        w = f" {w} "
        for n in range(lo, hi + 1):
            grams += [w[i:i + n] for i in range(len(w) - n + 1)]
    return grams


class CharVectors:
    """TF-IDF over character n-grams. A lightweight stand-in for embeddings:
    it tolerates spelling/dialect variation but is NOT semantic search."""

    def __init__(self, texts: list[str]):
        grams = [Counter(_char_ngrams(t)) for t in texts]
        df = Counter(g for c in grams for g in c)
        n = len(texts)
        self.idf = {g: math.log((n + 1) / (d + 1)) + 1 for g, d in df.items()}
        self.vecs = [self._weigh(c) for c in grams]

    def _weigh(self, counts: Counter) -> dict:
        v = {g: c * self.idf.get(g, 0.0) for g, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def scores(self, query: str) -> list[float]:
        q = self._weigh(Counter(_char_ngrams(query)))
        return [sum(w * v.get(g, 0.0) for g, w in q.items()) for v in self.vecs]


def rrf(*result_lists, top: int = 5, k: int = 60) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: merge several ranked lists by rank, not by score."""
    scores, found = {}, {}
    for results in result_lists:
        for rank, (_, chunk) in enumerate(results, start=1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1 / (k + rank)
            found[chunk["id"]] = chunk
    ranked = sorted(scores, key=lambda i: -scores[i])[:top]
    return [(scores[i], found[i]) for i in ranked]


class Retriever:
    def __init__(self, chunks: Optional[list[dict]] = None, include_superseded: bool = False):
        base = chunks if chunks is not None else knowledge_base()
        self.chunks = [c for c in base if include_superseded or c["status"] == "in force"]
        self._bm25 = BM25([tokens(c["text"]) or ["_"] for c in self.chunks])
        self._vec = CharVectors([c["text"] for c in self.chunks])

    def _top(self, scores: list[float], k: int):
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [(scores[i], self.chunks[i]) for i in order]

    def keyword(self, question: str, k: int = 5):
        return self._top(self._bm25.scores(tokens(question)), k)

    def vector(self, question: str, k: int = 5):
        return self._top(self._vec.scores(question), k)

    def hybrid(self, question: str, k: int = 5, depth: int = 20):
        return rrf(self.keyword(question, depth), self.vector(question, depth), top=k)

    def search(self, question: str, k: int = 5, method: str = "hybrid"):
        return getattr(self, method)(question, k)


# ----------------------------------------------------------------------------
# Retrieval evaluation (Hit@1, Hit@5, MRR) — 2 questions per section: formal + dialect
# ----------------------------------------------------------------------------
EVAL_QUESTIONS = [
    {"question": "كم عدد أيام الإجازة السنوية المستحقة للموظف؟", "source": "leave#الإجازة السنوية", "lang": "ar"},
    {"question": "أين أجد رصيد الإجازات المتبقي في النظام؟", "source": "leave#رصيد الإجازات", "lang": "ar"},
    {"question": "ما الحد الأقصى لساعات الاستئذان في اليوم؟", "source": "leave#الاستئذان", "lang": "ar"},
    {"question": "في أي يوم من الشهر ينزل الراتب؟", "source": "salary#موعد الراتب", "lang": "ar"},
    {"question": "كم يوماً تستغرق شهادة التعريف بالراتب؟", "source": "salary#شهادة التعريف بالراتب", "lang": "ar"},
    {"question": "كم عدد الدورات التدريبية المسموحة للموظف في السنة؟", "source": "training#طلب دورة تدريبية", "lang": "ar"},
    {"question": "خلال كم يوماً أرفع شهادة الحضور بعد الدورة؟", "source": "training#تقييم الدورة", "lang": "ar"},
    {"question": "كم مدة صلاحية الموقف المخصص للموظف؟", "source": "parking#طلب موقف سيارة", "lang": "ar"},
    {"question": "متى أحجز موقف الزائر؟", "source": "parking#مواقف الزوار", "lang": "ar"},
    {"question": "كم يوم قبل لازم أقدم على الإجازة؟", "source": "leave#الإجازة السنوية", "lang": "dialect"},
    {"question": "كيف أعرف كم باقي لي من إجازاتي؟", "source": "leave#رصيد الإجازات", "lang": "dialect"},
    {"question": "أبي أستأذن ساعتين، كم أقدر؟", "source": "leave#الاستئذان", "lang": "dialect"},
    {"question": "متى الراتب ينزل؟", "source": "salary#موعد الراتب", "lang": "dialect"},
    {"question": "كم يوم تطلع لي شهادة الراتب؟", "source": "salary#شهادة التعريف بالراتب", "lang": "dialect"},
    {"question": "أبي أسجل في دورة، كم لازم أسبق؟", "source": "training#طلب دورة تدريبية", "lang": "dialect"},
    {"question": "وش أسوي بعد ما أخلص الدورة؟", "source": "training#تقييم الدورة", "lang": "dialect"},
    {"question": "كيف أطلب موقف سيارة لي؟", "source": "parking#طلب موقف سيارة", "lang": "dialect"},
    {"question": "أبي موقف لضيفي، متى أحجزه؟", "source": "parking#مواقف الزوار", "lang": "dialect"},
]


def evaluate(search: Callable, questions: list[dict]) -> dict:
    """search(question, k) -> [(score, chunk), ...]"""
    h1 = h5 = rr = 0.0
    for q in questions:
        refs = [c["ref"] for _, c in search(q["question"], 5)]
        h1 += q["source"] in refs[:1]
        h5 += q["source"] in refs
        rr += 1 / (refs.index(q["source"]) + 1) if q["source"] in refs else 0
    n = len(questions) or 1
    return {"Hit@1": round(h1 / n, 2), "Hit@5": round(h5 / n, 2), "MRR": round(rr / n, 2)}


def compare_methods(retriever: Optional[Retriever] = None) -> dict:
    """BM25 vs vectors vs hybrid, overall and split by formal/dialect wording."""
    r = retriever or Retriever()
    table = {}
    for name in ("keyword", "vector", "hybrid"):
        fn = lambda q, k, _n=name: r.search(q, k, _n)
        table[name] = {
            "all": evaluate(fn, EVAL_QUESTIONS),
            "ar": evaluate(fn, [q for q in EVAL_QUESTIONS if q["lang"] == "ar"]),
            "dialect": evaluate(fn, [q for q in EVAL_QUESTIONS if q["lang"] == "dialect"]),
        }
    return table


# ============================================================================
# 4. Structured request: schema, validation, repair loop
# ============================================================================
REQUEST_TYPES = (
    "training_course", "parking_spot", "salary_certificate", "leave_balance",
    "salary_date", "permission_request", "policy_question", "other",
)
SYNONYMS = {
    "salary_letter": "salary_certificate", "payslip": "salary_certificate",
    "salary_cert": "salary_certificate", "vacation_balance": "leave_balance",
    "leave": "leave_balance", "parking": "parking_spot", "course": "training_course",
    "training": "training_course", "permission": "permission_request",
}


@dataclass
class Issue:
    field: str
    rule: str
    value: object


@dataclass
class EmployeeRequest:
    employee_id: Optional[str]
    date: Optional[str]
    request_type: str
    urgent: bool

    @classmethod
    def validate(cls, data: dict) -> tuple[Optional["EmployeeRequest"], list[Issue]]:
        issues: list[Issue] = []
        eid, date, rtype, urgent = (data.get("employee_id"), data.get("date"),
                                    data.get("request_type"), data.get("urgent"))
        if eid is not None and not (isinstance(eid, str) and re.fullmatch(r"E[0-9]{4}", eid)):
            issues.append(Issue("employee_id", "String should match pattern '^E[0-9]{4}$'", eid))
        if date is not None:
            try:
                dt.date.fromisoformat(date)
            except (TypeError, ValueError):
                issues.append(Issue("date", "Input should be a valid date (YYYY-MM-DD)", date))
        if rtype not in REQUEST_TYPES:
            issues.append(Issue("request_type", f"Input should be one of {list(REQUEST_TYPES)}", rtype))
        if not isinstance(urgent, bool):
            issues.append(Issue("urgent", "Input should be a valid boolean", urgent))
        if issues:
            return None, issues
        return cls(eid, date, rtype, urgent), []


def parse_date(value: str) -> Optional[dt.date]:
    value = value.translate(_AR_DIGITS).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return dt.datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def auto_repair(data: dict, issues: list[Issue]) -> dict:
    """Rule-based 'repair message' handler. With a real LLM, send the issues back to
    the model instead (see `repair_prompt`)."""
    fixed = dict(data)
    for i in issues:
        v = data.get(i.field)
        if not isinstance(v, str):
            continue
        if i.field == "employee_id":
            fixed["employee_id"] = re.sub(r"\s+", "", v.translate(_AR_DIGITS)).upper()
        elif i.field == "date":
            d = parse_date(v)
            if d:
                fixed["date"] = d.isoformat()
        elif i.field == "request_type":
            key = v.strip().lower().replace(" ", "_").replace("-", "_")
            fixed["request_type"] = SYNONYMS.get(key, key)
        elif i.field == "urgent":
            fixed["urgent"] = normalise(v) in {"true", "yes", "1", "نعم", "ايوه", "ضروري"}
    return fixed


def repair_prompt(issues: list[Issue]) -> str:
    """The message you would send back to an LLM so it fixes its own output."""
    lines = [f"Field: {i.field} | Rule: {i.rule} | Value: {i.value!r}" for i in issues]
    return "\n".join(lines) + "\nReply with corrected JSON only."


@dataclass
class RepairResult:
    ok: bool
    request: Optional[EmployeeRequest]
    attempts: int
    history: list = field(default_factory=list)
    last_issues: list = field(default_factory=list)


def validate_with_repair(reply: dict, repair_fn: Callable = auto_repair,
                         max_retries: int = 2) -> RepairResult:
    """Validate; on failure repair and retry, up to `max_retries` repairs."""
    data, history = dict(reply), []
    for attempt in range(max_retries + 1):
        req, issues = EmployeeRequest.validate(data)
        if req:
            return RepairResult(True, req, attempt, history)
        history.append([asdict(i) for i in issues])
        if attempt == max_retries:
            return RepairResult(False, None, attempt + 1, history, issues)
        data = repair_fn(data, issues)
    raise AssertionError("unreachable")


# ============================================================================
# 5. Understanding the message (offline rule-based "model")
# ============================================================================
_QUESTION_WORDS = {"كيف", "كم", "متي", "وش", "ماذا", "ما", "هل", "اين", "ليش", "لماذا", "شو"}
_URGENT = ("ضروري", "عاجل", "مستعجل", "بسرعه", "فوري")
_ACTION_TOPICS = {"parking": "parking_spot", "certificate": "salary_certificate",
                  "training": "training_course", "permission": "permission_request"}


def detect_topic(m: str) -> Optional[str]:
    if "موقف" in m or "مواقف" in m:
        return "parking"
    if "شهاده" in m and ("راتب" in m or "تعريف" in m):
        return "certificate"
    if "دوره" in m or "دورات" in m or "تدريب" in m:
        return "training"
    if "استئذان" in m or "استاذن" in m or "استئذن" in m:
        return "permission"
    if "اجاز" in m:
        return "leave"
    if "راتب" in m:
        return "salary"
    return None


def classify(message: str) -> str:
    m = normalise(message)
    words = re.findall(r"\w+", m)
    topic = detect_topic(m)
    is_question = ("؟" in message or "?" in message or (words and words[0] in _QUESTION_WORDS))
    if topic == "leave" and ("رصيد" in m or "باقي" in m):
        return "leave_balance"
    if topic == "salary" and is_question and {"ينزل", "تنزل", "موعد", "متي"} & set(words):
        return "salary_date"
    if is_question:
        return "policy_question"
    if topic in _ACTION_TOPICS:
        return _ACTION_TOPICS[topic]
    if topic in ("leave", "salary"):
        return "policy_question"
    return "other"


def extract_hours(message: str) -> int:
    m = normalise(message)
    if "ساعتين" in m:
        return 2
    found = re.search(r"(\d+)\s*ساع", m)
    return int(found.group(1)) if found else 1


def rule_based_extract(message: str, today: dt.date, employee_id: Optional[str] = None) -> dict:
    text = message.translate(_AR_DIGITS)
    eid = re.search(r"[Ee]\s?([0-9]{4})", text)
    iso = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return {
        "employee_id": f"E{eid.group(1)}" if eid else employee_id,
        "date": iso.group(0) if iso else today.isoformat(),
        "request_type": classify(message),
        "urgent": any(w in normalise(message) for w in _URGENT),
    }


# ============================================================================
# 6. HR tools (mock backend) + definitions to send to a model
# ============================================================================
class ToolError(Exception):
    pass


DEFAULT_EMPLOYEES = {
    "E1027": {"leave_days": 12, "courses_this_year": 1},
    "E2001": {"leave_days": 25, "courses_this_year": 2},   # already at the course limit
}
WEEKDAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]

TOOLS = [
    {"name": "get_leave_balance", "description": "Get the employee's remaining annual leave balance",
     "parameters": {"employee_id": "string E####"}},
    {"name": "get_salary_date", "description": "Get this month's salary payment date",
     "parameters": {"employee_id": "string E####", "date": "YYYY-MM-DD"}},
    {"name": "request_salary_certificate", "description": "Submit a salary certificate request",
     "parameters": {"employee_id": "string E####"}},
    {"name": "request_parking_spot", "description": "Submit a parking spot request",
     "parameters": {"employee_id": "string E####"}},
    {"name": "request_training_course", "description": "Submit a training course request",
     "parameters": {"employee_id": "string E####"}},
    {"name": "submit_permission_request", "description": "Submit an hourly permission request (max 4h/day)",
     "parameters": {"employee_id": "string E####", "hours": "integer 1-4"}},
]
TOOL_FOR_TYPE = {
    "leave_balance": "get_leave_balance", "salary_date": "get_salary_date",
    "salary_certificate": "request_salary_certificate", "parking_spot": "request_parking_spot",
    "training_course": "request_training_course", "permission_request": "submit_permission_request",
}


def salary_pay_date(ref: dt.date) -> dt.date:
    """27th of the month; if it lands on Fri/Sat (weekend) pay on the Thursday before."""
    d = dt.date(ref.year, ref.month, 27)
    while d.weekday() in (4, 5):
        d -= dt.timedelta(days=1)
    return d


class HRSystem:
    def __init__(self):
        self.employees = copy.deepcopy(DEFAULT_EMPLOYEES)
        self.parking_free = 2
        self._seq = 1000

    def _ticket(self) -> str:
        self._seq += 1
        return f"HR-{self._seq}"

    def _emp(self, employee_id: str) -> dict:
        if employee_id == "E3333":                       # simulates a backend outage
            raise ToolError("Timeout")
        if employee_id not in self.employees:
            raise ToolError("Unknown employee")
        return self.employees[employee_id]

    def get_leave_balance(self, employee_id, **_):
        return {"remaining_days": self._emp(employee_id)["leave_days"], "leave_type": "annual"}

    def get_salary_date(self, employee_id, date, **_):
        self._emp(employee_id)
        ref = dt.date.fromisoformat(date)
        pay = salary_pay_date(ref)
        return {"salary_date": pay.isoformat(), "weekday": WEEKDAYS_AR[pay.weekday()],
                "shifted": pay.day != 27, "paid": ref >= pay}

    def request_salary_certificate(self, employee_id, **_):
        self._emp(employee_id)
        return {"ticket": self._ticket(), "ready_in_working_days": 2, "valid_days": 30}

    def request_parking_spot(self, employee_id, **_):
        self._emp(employee_id)
        status = "assigned" if self.parking_free > 0 else "waitlist"
        if status == "assigned":
            self.parking_free -= 1
        return {"ticket": self._ticket(), "status": status, "valid_months": 12}

    def request_training_course(self, employee_id, **_):
        emp = self._emp(employee_id)
        if emp["courses_this_year"] >= 2:
            raise ToolError("Course limit reached")
        emp["courses_this_year"] += 1
        return {"ticket": self._ticket(), "apply_days_before": 14,
                "approvals": ["direct manager", "training department"]}

    def submit_permission_request(self, employee_id, hours=1, **_):
        self._emp(employee_id)
        if hours > 4:
            raise ToolError("Max 4 hours per day")
        return {"ticket": self._ticket(), "hours": hours}

    def call(self, name: str, **kwargs) -> dict:
        try:
            return getattr(self, name)(**kwargs)
        except ToolError as e:
            return {"error": str(e)}


# ============================================================================
# 7. Grounded answers: scripted answerer, LLM prompt, citation checker
# ============================================================================
SYSTEM_PROMPT = (f"You are {PROJECT_NAME}, an AI assistant for employee services. "
                 "Answer only from the passages. Cite the reference in square brackets "
                 "like [P1.1]. If the answer is missing, reply NOT_IN_CORPUS. Answer in Arabic. "
                 "If off-topic, reply: \"I can only help with employee services requests.\"")


def build_messages(question: str, hits: list) -> list[dict]:
    passages = "\n".join(f"[{c['id']}] {c['text']}" for _, c in hits)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"PASSAGES:\n{passages}\nQUESTION: {question}"}]


def scripted_answer(question: str, hits: list) -> str:
    """Offline answerer: best-matching sentence from the top passages + citation."""
    q = set(tokens(question))
    best, best_score = None, -1
    for _, c in hits[:3]:
        body = c["text"].split("\n", 1)[1] if c["text"].startswith("##") else c["text"]
        for sentence in re.split(r"(?<=[.!؟?])\s+", body.strip()):
            score = len(q & set(tokens(sentence)))
            if score > best_score:
                best, best_score = (c["id"], sentence.strip()), score
    cid, sentence = best
    return f"{sentence} [{cid}]"


def _numbers(text: str) -> set:
    return set(re.findall(r"\d+", normalise(re.sub(r"\[P\d+\.\d+\]", "", text))))


def check_citations(text: str, citations: list, hits: list, status: dict,
                    must_contain: Optional[str] = None) -> dict:
    given = {c["id"]: c["text"] for _, c in hits}
    cited = bool(citations)
    cited_text = " ".join(given.get(r, "") for r in citations)
    result = {
        "cited": cited,
        "exists": cited and all(r in status for r in citations),
        "given": cited and all(r in given for r in citations),
        "in_force": cited and all(status.get(r) == "in force" for r in citations),
        # every number in the answer must appear in a cited passage
        "numbers_ok": cited and _numbers(text) <= _numbers(cited_text),
    }
    if must_contain is not None:
        mc = normalise(must_contain)
        result["supports"] = cited and mc in normalise(text) and mc in normalise(cited_text)
    return result


CITATION_QUESTIONS = [
    {"question": "كم عدد أيام الإجازة السنوية المستحقة للموظف؟", "source": "P1.1", "must_contain": "30"},
    {"question": "متى يتم تحديث رصيد الإجازات؟", "source": "P1.2", "must_contain": "شهر"},
    {"question": "ما الحد الأقصى لساعات الاستئذان في اليوم؟", "source": "P1.3", "must_contain": "4"},
    {"question": "في أي يوم من الشهر ينزل الراتب؟", "source": "P2.1", "must_contain": "27"},
    {"question": "كم مدة صلاحية شهادة التعريف بالراتب؟", "source": "P2.2", "must_contain": "30"},
    {"question": "قبل كم يوماً من موعد الدورة أقدم الطلب؟", "source": "P3.1", "must_contain": "14"},
    {"question": "خلال كم يوماً أرفع شهادة الحضور بعد الدورة؟", "source": "P3.2", "must_contain": "7"},
    {"question": "كم مدة صلاحية الموقف المخصص للموظف؟", "source": "P4.1", "must_contain": "سنة"},
    {"question": "كم مدة حجز موقف الزائر؟", "source": "P4.2", "must_contain": "واحد"},
]


def evaluate_citations(retriever: Retriever, answer_fn: Callable = scripted_answer) -> dict:
    """Share of answers passing each citation check (compare with/without superseded pages)."""
    status = {c["id"]: c["status"] for c in knowledge_base()}
    rows = []
    for q in CITATION_QUESTIONS:
        hits = retriever.search(q["question"], 4)
        text = answer_fn(q["question"], hits)
        cites = re.findall(r"\[(P\d+\.\d+)\]", text)
        row = check_citations(text, cites, hits, status, q["must_contain"])
        row["right_section"] = q["source"] in cites
        rows.append(row)
    return {k: round(sum(r[k] for r in rows) / len(rows), 2) for k in rows[0]}


# ============================================================================
# 8. Cost, latency and peak load planner
# ============================================================================
EXAMPLE_PRICES = {"Small model": (0.10, 0.40), "Large model": (3.00, 15.00)}  # USD per 1M tokens (examples)


def capacity_report(employees: int = 250, questions_per_employee: int = 3, mean_out: int = 60,
                    ttft: float = 0.6, tps: float = 40, peak_share: float = 0.15,
                    prices: Optional[dict] = None) -> dict:
    prices = prices or EXAMPLE_PRICES
    avg_msg = sum(estimate_tokens(q["question"]) for q in EVAL_QUESTIONS) / len(EVAL_QUESTIONS)
    mean_in = round(estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(json.dumps(TOOLS)) + avg_msg)
    daily = employees * questions_per_employee
    cost = {name: round(daily * (mean_in * p_in + mean_out * p_out) / 1_000_000, 4)
            for name, (p_in, p_out) in prices.items()}
    peak_requests = daily * peak_share
    return {
        "daily_messages": daily, "mean_input_tokens": mean_in, "mean_output_tokens": mean_out,
        "daily_cost_usd": cost, "latency_seconds": round(ttft + mean_out / tps, 2),
        "peak_hour_requests": int(peak_requests),
        "peak_requests_per_second": round(peak_requests / 3600, 3),
        "note": "token counts are estimates; use the provider's usage field for exact numbers",
    }


# ============================================================================
# 9. The assistant
# ============================================================================
@dataclass
class Reply:
    text: str
    route: str                      # tool | rag | human | refusal | ask
    request_type: str = "other"
    citations: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    queued: bool = False
    repairs: int = 0
    retry_delays: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Daleel:
    MAX_REPAIRS = 2
    MAX_TOOL_RETRIES = 3
    BASE_DELAY = 0.5

    def __init__(self, extract_fn: Optional[Callable] = None, llm_fn: Optional[Callable] = None,
                 repair_fn: Callable = auto_repair, retriever: Optional[Retriever] = None,
                 sleep: Callable = time.sleep):
        self.extract_fn = extract_fn or rule_based_extract
        self.llm_fn = llm_fn                       # llm_fn(messages) -> str
        self.repair_fn = repair_fn
        self.retriever = retriever or Retriever()
        self.status = {c["id"]: c["status"] for c in knowledge_base()}
        self.hr = HRSystem()
        self.human_queue: list[dict] = []
        self.log: list[dict] = []
        self._sleep = sleep

    # -- public -------------------------------------------------------------
    def handle(self, message: str, employee_id: Optional[str] = None,
               today: Optional[dt.date] = None) -> Reply:
        today = today or dt.date.today()
        raw = self.extract_fn(message, today, employee_id)
        rr = validate_with_repair(raw, self.repair_fn, self.MAX_REPAIRS)
        if not rr.ok:
            reply = self._escalate(message, "extraction failed validation", raw, employee_id,
                                   "تعذّر فهم الطلب بشكل دقيق، حوّلته لفريق الموارد البشرية.")
            reply.repairs = rr.attempts - 1
            return self._record(message, reply)

        req = rr.request
        if not req.employee_id:
            req.employee_id = employee_id
        if req.request_type == "other":
            reply = Reply("أقدر أساعدك فقط في طلبات خدمات الموظفين (إجازات، رواتب، تدريب، مواقف).",
                          "refusal", "other")
        elif req.request_type == "policy_question":
            reply = self._answer_policy(message, req)
        elif not req.employee_id:
            reply = Reply("ممكن رقمك الوظيفي؟ مثال: E1027", "ask", req.request_type)
        else:
            reply = self._run_tool(message, req, today)
        reply.repairs = rr.attempts
        return self._record(message, reply, req)

    def pending_queue(self) -> list[dict]:
        """Urgent items first, then oldest first."""
        return sorted(self.human_queue, key=lambda x: (x["priority"] != "urgent", x["id"]))

    def export_log(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for row in self.log:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # -- internals ----------------------------------------------------------
    def _record(self, message, reply: Reply, req: Optional[EmployeeRequest] = None) -> Reply:
        self.log.append({"message": message, "route": reply.route,
                         "request_type": reply.request_type, "queued": reply.queued,
                         "urgent": bool(req and req.urgent), "repairs": reply.repairs})
        return reply

    def _escalate(self, message, reason, raw, employee_id, text) -> Reply:
        urgent = bool(isinstance(raw, dict) and raw.get("urgent") is True) or \
            any(w in normalise(message) for w in _URGENT)
        self.human_queue.append({"id": len(self.human_queue) + 1, "message": message,
                                 "reason": reason, "employee_id": employee_id,
                                 "priority": "urgent" if urgent else "normal"})
        return Reply(text, "human", "other", queued=True)

    def _answer_policy(self, message: str, req: EmployeeRequest) -> Reply:
        hits = self.retriever.search(message, 4)
        top_keyword = self.retriever.keyword(message, 1)
        if not top_keyword or top_keyword[0][0] <= 0:
            reply = self._escalate(message, "NOT_IN_CORPUS", asdict(req), req.employee_id,
                                   "ما لقيت إجابة واضحة في سياسات الجهة، حوّلت سؤالك لفريق الموارد البشرية.")
            reply.request_type = "policy_question"
            return reply
        text = (self.llm_fn(build_messages(message, hits)) if self.llm_fn
                else scripted_answer(message, hits))
        citations = re.findall(r"\[(P\d+\.\d+)\]", text)
        checks = check_citations(text, citations, hits, self.status)
        if not all(checks.values()):
            reply = self._escalate(message, f"citation check failed: {checks}", asdict(req),
                                   req.employee_id,
                                   "ما قدرت أتأكد من المصدر، حوّلت سؤالك لفريق الموارد البشرية.")
            reply.request_type, reply.checks = "policy_question", checks
            return reply
        return Reply(text, "rag", "policy_question", citations, checks=checks)

    def _call_with_retry(self, name: str, **kwargs) -> tuple[dict, list]:
        delays = []
        for attempt in range(self.MAX_TOOL_RETRIES):
            result = self.hr.call(name, **kwargs)
            if result.get("error") != "Timeout":
                return result, delays
            if attempt < self.MAX_TOOL_RETRIES - 1:
                delay = self.BASE_DELAY * 2 ** attempt        # 0.5s, 1s, ...
                delays.append(delay)
                self._sleep(delay)
        return result, delays

    def _run_tool(self, message: str, req: EmployeeRequest, today: dt.date) -> Reply:
        name = TOOL_FOR_TYPE[req.request_type]
        kwargs = {"employee_id": req.employee_id, "date": req.date or today.isoformat()}
        if req.request_type == "permission_request":
            kwargs["hours"] = extract_hours(message)
        result, delays = self._call_with_retry(name, **kwargs)

        if "error" in result:
            err = result["error"]
            if err == "Unknown employee":
                return Reply("ما لقيت هذا الرقم الوظيفي، تأكد منه وأعد المحاولة.", "tool",
                             req.request_type, data=result)
            if err == "Timeout":
                reply = self._escalate(message, "tool timeout after retries", asdict(req),
                                       req.employee_id,
                                       "النظام متأخر في الرد، حوّلت طلبك لفريق الموارد البشرية.")
                reply.request_type, reply.data, reply.retry_delays = req.request_type, result, delays
                return reply
            return Reply(f"تعذّر تنفيذ الطلب: {self._error_ar(err)}", "tool", req.request_type, data=result)
        return Reply(self._compose(req.request_type, result), "tool", req.request_type,
                     data=result, retry_delays=delays)

    @staticmethod
    def _error_ar(err: str) -> str:
        return {"Course limit reached": "وصلت للحد الأقصى (دورتان في السنة).",
                "Max 4 hours per day": "الحد الأقصى للاستئذان 4 ساعات في اليوم."}.get(err, err)

    @staticmethod
    def _compose(rtype: str, r: dict) -> str:
        if rtype == "leave_balance":
            return f"رصيد إجازتك السنوية المتبقي: {r['remaining_days']} يوم."
        if rtype == "salary_date":
            note = " (قدّمناه لأن 27 توافق عطلة نهاية الأسبوع)" if r["shifted"] else ""
            state = "نزل" if r["paid"] else "ينزل"
            return f"راتب هذا الشهر {state} يوم {r['weekday']} {r['salary_date']}{note}."
        if rtype == "salary_certificate":
            return (f"تم رفع طلب شهادة التعريف بالراتب، رقم الطلب {r['ticket']}. "
                    f"تصدر خلال يومي عمل وتصلح {r['valid_days']} يوماً.")
        if rtype == "parking_spot":
            if r["status"] == "assigned":
                return f"تم تخصيص موقف لك لمدة سنة، رقم الطلب {r['ticket']}."
            return f"المواقف ممتلئة حالياً، أضفتك لقائمة الانتظار، رقم الطلب {r['ticket']}."
        if rtype == "training_course":
            return (f"تم رفع طلب الدورة، رقم الطلب {r['ticket']}. يحتاج موافقة المدير المباشر "
                    f"وإدارة التدريب، وقدّمه قبل الموعد بـ {r['apply_days_before']} يوماً على الأقل.")
        if rtype == "permission_request":
            h = r["hours"]
            span = "ساعة" if h == 1 else "ساعتين" if h == 2 else f"{h} ساعات"
            return f"تم رفع طلب استئذان لمدة {span}، رقم الطلب {r['ticket']}."
        return json.dumps(r, ensure_ascii=False)


# ============================================================================
# 10. Tiny interactive chat:  python daleel.py
# ============================================================================
def chat(employee_id: str = "E1027") -> None:
    bot = Daleel()
    print(f"{PROJECT_NAME} — اكتب سؤالك (exit للخروج). الموظف الحالي: {employee_id}")
    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"exit", "quit", "خروج"}:
            break
        if message:
            reply = bot.handle(message, employee_id)
            print(f"[{reply.route}] {reply.text}\n")


if __name__ == "__main__":
    chat()
