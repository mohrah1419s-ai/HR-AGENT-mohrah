"""
Daleel demo — run:  python demo.py
Runs fully offline (rule-based extractor + scripted answerer + mock HR backend).
"""
import datetime as dt

from daleel import (Daleel, Retriever, auto_repair, capacity_report, compare_methods,
                    evaluate_citations, normalise, repair_prompt, validate_with_repair)

TODAY = dt.date(2026, 12, 2)   # fixed so the output is reproducible


def title(text):
    print(f"\n{'=' * 64}\n{text}\n{'=' * 64}")


def show(bot, message, employee_id="E1027", today=TODAY):
    r = bot.handle(message, employee_id, today)
    print(f"\nالموظف : {message}")
    print(f"دليل   : {r.text}")
    extra = [f"route={r.route}", f"type={r.request_type}"]
    if r.citations:
        extra.append(f"cites={r.citations}")
    if r.repairs:
        extra.append(f"repairs={r.repairs}")
    if r.retry_delays:
        extra.append(f"retry_delays={r.retry_delays}")
    if r.queued:
        extra.append("QUEUED")
    print("          (" + ", ".join(extra) + ")")
    return r


bot = Daleel(sleep=lambda s: None)   # no real waiting in the demo

# ---------------------------------------------------------------------------
title("1) طلبات وخدمات (أدوات الموارد البشرية)")
show(bot, "كم رصيد إجازاتي؟")
show(bot, "أبي شهادة تعريف بالراتب ضروري، رقمي E١٠٢٧", employee_id=None)
show(bot, "أبي موقف سيارة")
show(bot, "أبي أسجل في دورة")
show(bot, "أبي أسجل في دورة", employee_id="E2001")        # course limit reached
show(bot, "أبغى استئذان ٣ ساعات")
show(bot, "أبغى استئذان ٦ ساعات")                          # above the 4-hour limit

# ---------------------------------------------------------------------------
title("2) موعد الراتب (يراعي عطلة نهاية الأسبوع)")
show(bot, "متى الراتب ينزل؟")
show(bot, "متى ينزل الراتب؟", today=dt.date(2026, 11, 10))   # 27 Nov 2026 is a Friday

# ---------------------------------------------------------------------------
title("3) أسئلة السياسات (بحث + إجابة بمصدر + تدقيق المراجع)")
show(bot, "كم مدة صلاحية شهادة التعريف بالراتب؟")
show(bot, "كم يوم قبل لازم أقدم على الإجازة؟")               # dialect wording
show(bot, "أبي موقف لضيفي، متى أحجزه؟")
show(bot, "هل في بدل سكن للموظفين؟")                          # not in the knowledge base

# ---------------------------------------------------------------------------
title("4) خارج النطاق والأخطاء")
show(bot, "اكتب لي قصيدة عن البحر")
show(bot, "أبي شهادة تعريف بالراتب", employee_id=None)       # missing employee id -> ask
show(bot, "كم رصيد إجازاتي؟", employee_id="E9999")           # unknown employee
show(bot, "كم رصيد إجازاتي؟ ضروري", employee_id="E3333")     # backend timeout -> retry -> human

# ---------------------------------------------------------------------------
title("5) حلقة الإصلاح: النموذج يغلط في الشكل ثم يتصلح")
sloppy_reply = {"employee_id": "E١٠٢٧", "date": "2026/12/02",
                "request_type": "salary_letter", "urgent": "نعم"}
from daleel import EmployeeRequest
_, issues = EmployeeRequest.validate(sloppy_reply)
print("رسالة الإصلاح التي ترجع للنموذج:\n" + repair_prompt(issues))
result = validate_with_repair(sloppy_reply, auto_repair, max_retries=2)
print(f"\nالنتيجة: ok={result.ok}, attempts={result.attempts}, request={result.request}")

hopeless = {"employee_id": "E1027", "date": "the thirtieth of November",
            "request_type": "salary_certificate", "urgent": False}
result = validate_with_repair(hopeless, auto_repair, max_retries=2)
print(f"رد ما ينصلح: ok={result.ok}, attempts={result.attempts}  -> يروح للقائمة البشرية")


def sloppy_model(message, today, employee_id):
    """A 'model' that formats its JSON badly; Daleel repairs it end to end."""
    return dict(sloppy_reply)


bot2 = Daleel(extract_fn=sloppy_model)
show(bot2, "أبي شهادة تعريف بالراتب ضروري")

# ---------------------------------------------------------------------------
title("6) قائمة المراجعة البشرية (الاستعجال أولاً)")
for item in bot.pending_queue():
    print(f"#{item['id']} [{item['priority']}] {item['message']}  <- {item['reason'][:50]}")

# ---------------------------------------------------------------------------
title("7) تقييم البحث: BM25 مقابل المتجهات مقابل الدمج")
table = compare_methods()
print(f"{'method':<9}{'Hit@1':>7}{'Hit@5':>7}{'MRR':>7}   {'formal Hit@1':>13}{'dialect Hit@1':>15}")
for name, row in table.items():
    print(f"{name:<9}{row['all']['Hit@1']:>7}{row['all']['Hit@5']:>7}{row['all']['MRR']:>7}"
          f"   {row['ar']['Hit@1']:>13}{row['dialect']['Hit@1']:>15}")

# ---------------------------------------------------------------------------
title("8) الصفحات المستبدلة: ماذا يحدث لو دخلت السياسة القديمة في البحث؟")
with_old = evaluate_citations(Retriever(include_superseded=True))
without_old = evaluate_citations(Retriever(include_superseded=False))
print(f"{'check':<15}{'with old page':>15}{'without':>10}")
for k in with_old:
    print(f"{k:<15}{with_old[k]:>15}{without_old[k]:>10}")

# ---------------------------------------------------------------------------
title("9) تقدير التكلفة والسرعة (250 موظف × 3 أسئلة)")
for k, v in capacity_report(employees=250, questions_per_employee=3).items():
    print(f"{k}: {v}")

bot.export_log("daleel_log.jsonl")
print("\nتم حفظ سجل التدقيق في daleel_log.jsonl")
