"""
KAP olay tablosu (Adim 1)

Ham KAP dosyasi (all_kap_summary_YYYY.json) ile GPT ciktisini
(all_kap_sentiment_YYYY.json) kap_id uzerinden birlestirir ve
her haber icin tek satirlik bir tablo uretir.

Kullanim:
    python build_events.py --raw all_kap_summary_2016.json \
                           --gpt all_kap_sentiment_2016.json \
                           --out cikti/

Birden fazla yil icin --raw ve --gpt tekrar verilebilir (ayni sirayla).
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# GPT event_type -> kanonik tip
# GPT serbest snake_case uretiyor; ayni seyin farkli yazimlarini birlestiriyoruz.
# Listede olmayan yeni bir deger gelirse oldugu gibi kalir ve raporda gorunur.
# ---------------------------------------------------------------------------
EVENT_TYPE_MAP = {
    # pay alim satim (iceriden / ortak islemleri)
    "share_buy_transaction": "insider_share_trade",
    "share_purchase": "insider_share_trade",
    "share_transaction": "insider_share_trade",
    "share_buy": "insider_share_trade",
    "share_purchase_notification": "insider_share_trade",
    "share_purchase_transaction": "insider_share_trade",
    "insider_share_purchase": "insider_share_trade",
    "share_sale_pre_notification": "insider_share_trade",
    "share_sale_major_holder": "insider_share_trade",
    "share_sale_notification": "insider_share_trade",
    # geri alim
    "share_buyback_transaction": "share_buyback",
    # borclanma araci ihraci
    "debt_issuance_approval": "debt_issuance",
    "debt_issuance_announcement": "debt_issuance",
    "debt_instrument_listing": "debt_issuance",
    "debt_issuance_start": "debt_issuance",
    "debt_issuance_settlement": "debt_issuance",
    "new_project_financing": "debt_issuance",
    # borclanma araci itfa / geri odeme
    "debt_maturity": "debt_repayment",
    "debt_maturity_repayment": "debt_repayment",
    "debt_maturity_redemption": "debt_repayment",
    "debt_redemption": "debt_repayment",
    "debt_issuance_redemption": "debt_repayment",
    "debt_issuance_maturity": "debt_repayment",
    "debt_buyback": "debt_repayment",
    "debt_repurchase": "debt_repayment",
    # degerleme raporu (GYO)
    "asset_valuation": "valuation_report",
    "asset_valuation_report": "valuation_report",
    # varlik alimi
    "asset_purchase": "asset_acquisition",
    "noncurrent_asset_acquisition": "asset_acquisition",
    # diger birlestirmeler
    "merger": "merger_acquisition",
    "corporate_governance_rating": "rating_action",
    "financial_statement_component": "financial_results",
    "responsibility_statement": "routine_disclosure",
    "settlement_agreement": "litigation",
    "labor_contract_negotiation": "operational_update",
    "labor_negotiation_update": "operational_update",
    "debt_issuance_listing": "debt_issuance",
    "debt_payment_notice": "debt_repayment",
    "dividend_policy_update": "dividend_distribution",
    "share_buyback_program": "share_buyback",
    "share_buy_market_authorization": "share_buyback",
    "share_sale": "insider_share_trade",
    "share_sale_block_trade": "insider_share_trade",
    "share_sale_to_investors": "insider_share_trade",
    "financial_asset_acquisition": "asset_acquisition",
    "asset_sale_purchase": "asset_sale",
    "partial_spin_off": "merger_acquisition",
    "corporate_restructuring": "merger_acquisition",
}

# Kanonik tip listesi. Bunlarin disinda kalan her GPT degeri anahtar kelime
# kuraliyla bunlardan birine indirilir; hicbirine uymazsa "other" olur.
CORE_TYPES = {
    "routine_disclosure", "financial_results", "operational_update", "debt_issuance",
    "debt_repayment", "corporate_governance", "share_buyback", "dividend_distribution",
    "share_transfer", "general_assembly", "new_contract", "capital_increase", "other",
    "board_activity_report", "rating_action", "related_party_transaction", "asset_sale",
    "asset_acquisition", "litigation", "merger_acquisition", "tender_result",
    "insider_share_trade", "regulatory_approval", "valuation_report", "guidance_revision",
    "financial_calendar", "contract_termination", "executive_departure",
}

# Sira onemli: ilk eslesen kural kazanir.
KEYWORD_RULES = [
    (("executive_departure", "ceo_resign", "cfo_resign", "general_manager_resign"), "executive_departure"),
    (("buyback",), "share_buyback"),
    (("debt", "bond", "sukuk", "coupon", "bill"), None),  # asagida ayrica ele aliniyor
    (("dividend", "profit_distribution"), "dividend_distribution"),
    (("merger", "acquisition_of_company", "spin_off", "spinoff", "demerger", "restructur", "partial_division"), "merger_acquisition"),
    (("contract_termin", "contract_cancel", "termination", "cancellation"), "contract_termination"),
    (("tender", "auction", "bid"), "tender_result"),
    (("asset_sale", "disposal", "divest", "sale_of_asset", "subsidiary_sale"), "asset_sale"),
    (("asset_acqui", "asset_purchase", "acquisition"), "asset_acquisition"),
    (("contract", "order", "agreement", "partnership", "business_relation"), "new_contract"),
    (("rating",), "rating_action"),
    (("valuation",), "valuation_report"),
    (("capital_increase", "capital_decrease", "capital_reduction", "bonus_issue", "rights_issue", "registered_capital", "capital"), "capital_increase"),
    (("litig", "lawsuit", "court", "penalt", "fine", "tax_", "investigation", "sanction", "legal"), "litigation"),
    (("insider", "share_buy", "share_sale", "share_purchase", "share_trans", "shareholding", "stake"), "insider_share_trade"),
    (("share_transfer", "ownership"), "share_transfer"),
    (("related_party",), "related_party_transaction"),
    (("general_assembly", "agm", "egm"), "general_assembly"),
    (("guidance", "forecast", "outlook", "target"), "guidance_revision"),
    (("financial_result", "earnings", "financial_statement", "financial_report", "interim"), "financial_results"),
    (("calendar",), "financial_calendar"),
    (("regulat", "approval", "licen", "permit", "spk", "cmb"), "regulatory_approval"),
    (("board", "governance", "executive", "management", "appointment", "director", "committee", "articles"), "corporate_governance"),
    (("operation", "production", "capacity", "investment", "project", "labor", "strike", "sales_volume", "traffic"), "operational_update"),
    (("routine", "responsibility", "announcement", "notification", "disclosure"), "routine_disclosure"),
]


def canonical_event_type(raw):
    if not isinstance(raw, str) or not raw:
        return None
    if raw in EVENT_TYPE_MAP:
        return EVENT_TYPE_MAP[raw]
    if raw in CORE_TYPES:
        return raw
    r = raw.lower()
    for keys, target in KEYWORD_RULES:
        if any(k in r for k in keys):
            if target is None:  # borclanma araci
                return "debt_repayment" if any(k in r for k in ("repay", "matur", "redemp", "payment", "buyback", "repurchase", "coupon")) else "debt_issuance"
            return target
    return "other"


# Anlasma yasam dongusu icin takip edilecek tipler (Adim 5'te kullanilacak)
DEAL_TYPES = {
    "merger_acquisition", "asset_sale", "asset_acquisition", "share_transfer",
    "new_contract", "tender_result", "contract_termination", "regulatory_approval",
}

TITLE_RE = re.compile(r"^(\d{2}\.\d{2}\.\d{4}) (\d{2}:\d{2}) (.*?) - (.*)$")
DATE_RE = re.compile(r"\d{2}[./]\d{2}[./]\d{4}")
SIG_TS_RE = re.compile(r"\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}")
NUM_RE = re.compile(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:,\d+)?")


def norm(text):
    return unicodedata.normalize("NFC", text or "")


def flag(text, label):
    """'Guncelleme mi ?Evet' gibi bayraklari bulur. Yoksa None."""
    m = re.search(label + r"\s*\??\s*(Evet|Hayır|Yes|No)\b", text)
    if not m:
        return None
    return m.group(1) in ("Evet", "Yes")


def parse_subject(text):
    """Ozet Bilgi satirini (bildirimin konusu) cikarir."""
    m = re.search(r"Özet Bilgi\s*\n([^\n|]+)", text)          # eski format
    if not m:
        m = re.search(r"Özet Bilgi ([^\n|]+?)(?: Yapılan Açıklama|\n|$)", text)  # yeni format
    if not m:
        return None
    subj = m.group(1).strip()
    if subj in ("İlgili Şirketler", "Related Companies", ""):
        return None
    return subj


def parse_prev_dates(text):
    """'Konuya Iliskin Daha Once Yapilan Aciklamanin Tarihi' satirindaki tarihler."""
    m = re.search(r"Daha Önce Yapılan Açıklamanın Tarihi[^\n]*", text)
    if not m:
        return None, []
    dates = sorted({d.replace("/", ".") for d in DATE_RE.findall(m.group(0))},
                   key=lambda d: (d[6:], d[3:5], d[:2]))
    return True, dates


def parse_related(text):
    m = re.search(r"Related Companies\[([^\]]*)\]", text)
    if not m or not m.group(1).strip():
        return None
    return m.group(1).strip()


def session_flag(hhmm):
    """Yaklasik seans siniflamasi. Kesin islem gunu fiyat takvimi gelince atanacak."""
    h, m = map(int, hhmm.split(":"))
    minutes = h * 60 + m
    if minutes < 9 * 60 + 30:
        return "seans_oncesi"
    if minutes < 18 * 60:
        return "seans_ici"
    return "seans_sonrasi"


def primary_field(fields):
    for f in fields or []:
        if f.get("is_primary"):
            return f
    return None


def field_value(fields, label):
    for f in fields or []:
        if (f.get("label") or "").strip().lower() == label.lower():
            return f.get("value")
    return None


MULT = {"bin": 1e3, "thousand": 1e3, "milyon": 1e6, "mn": 1e6, "mio": 1e6, "million": 1e6,
        "milyar": 1e9, "mlr": 1e9, "billion": 1e9, "trilyon": 1e12}
TEXT_NUM_RE = re.compile(
    r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?)"
    r"(?:\s*\([^)]{1,20}\))?\s*(bin|milyon|milyar|trilyon|mn|mio|mlr|thousand|million|billion)?",
    re.IGNORECASE)


def to_float(tok):
    """Turkce (1.234,5) ve Ingilizce (1,234.5) sayi bicimlerini cevirir."""
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok):
        return float(tok.replace(",", ""))
    return float(tok.replace(".", "").replace(",", "."))


def numbers_in(text):
    vals = set()
    for tok, mult in TEXT_NUM_RE.findall(text or ""):
        try:
            v = to_float(tok)
        except ValueError:
            continue
        vals.add(v)
        if mult:
            m = mult.lower().replace("̇", "")  # "BİN".lower() -> "bi̇n" sorununu duzeltir
            if m in MULT:
                vals.add(v * MULT[m])
    return vals


def amount_found_in(amount, *texts):
    """GPT'nin ana tutari ham metinde (milyon/milyar carpanlari dahil) geciyor mu?
    Gecmiyorsa ya GPT hesaplamistir (adet x fiyat gibi) ya da hatadir."""
    if amount is None or abs(amount) < 100:
        return None
    target = abs(amount)
    for v in numbers_in(" ".join(t or "" for t in texts)):
        if v and abs(v - target) / target < 0.005:
            return True
    return False


def scalar_amount(amount):
    if isinstance(amount, (int, float)):
        return float(amount)
    if isinstance(amount, dict):
        for k in ("current", "current_max", "max", "min"):
            if isinstance(amount.get(k), (int, float)):
                return float(amount[k])
    return None


def load(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return [h for v in data["tickers"].values() for h in v["haber"]]


def build(raw_paths, gpt_paths):
    rows, field_rows, problems = [], [], []

    for raw_path, gpt_path in zip(raw_paths, gpt_paths):
        raw = {h["kap_id"]: h for h in load(raw_path)}
        gpt = {h["kap_id"]: h for h in load(gpt_path)}
        for kid in raw.keys() - gpt.keys():
            problems.append({"kap_id": kid, "problem": "gpt_ciktisi_yok", "file": str(raw_path)})
        for kid in gpt.keys() - raw.keys():
            problems.append({"kap_id": kid, "problem": "ham_veri_yok", "file": str(gpt_path)})

        for kid, h in raw.items():
            g = gpt.get(kid, {})
            text = norm(h.get("main_text"))
            title = norm(h.get("haber_title"))
            tm = TITLE_RE.match(title)
            if not tm:
                # Ornek: cok sayida hisseyi listeleyen Borsa duyurulari ("KAP: [AEFES AKBNK ...]").
                # Sirket haberi olmadigi icin tabloya alinmiyor, problems.csv'ye yaziliyor.
                problems.append({"kap_id": kid, "problem": "baslik_parse_edilemedi", "file": title[:200]})
                continue
            d, t, company, dtype = tm.groups()
            published = pd.to_datetime(f"{d} {t}", format="%d.%m.%Y %H:%M")
            has_prev_field, prev_dates = parse_prev_dates(text)
            sigs = sorted(pd.to_datetime(SIG_TS_RE.findall(text), format="%d.%m.%Y %H:%M:%S"))
            atts = h.get("attachments") or []
            att_summaries = " ".join(a.get("summary") or "" for a in atts)
            fields = g.get("extracted_fields") or []
            prim = primary_field(fields)
            et_raw = g.get("event_type")
            et = canonical_event_type(et_raw)

            rows.append({
                # kimlik
                "kap_id": kid,
                "ticker": h.get("ticker"),
                "company": company.strip(),
                "kap_url": h.get("kap_url"),
                # zaman
                "published_at": published,
                "weekday": published.day_name(),
                "session_flag": session_flag(t),
                "first_signature_at": sigs[0] if sigs else pd.NaT,
                "last_signature_at": sigs[-1] if sigs else pd.NaT,
                # KAP'in kendi siniflamasi (deterministik)
                "disclosure_type": dtype.strip(),
                "subject": parse_subject(text),
                "format_version": "v1_pipe" if "\n|" in text else "v2_flat",
                "is_update": flag(text, r"Güncelleme mi"),
                "is_correction": flag(text, r"Düzeltme mi"),
                "is_delayed": flag(text, r"Ertelenmiş Bir Açıklama mı"),
                "has_prev_ref_field": bool(has_prev_field),
                "prev_ref_dates": ";".join(prev_dates),
                "n_prev_ref_dates": len(prev_dates),
                "related_companies": parse_related(text),
                "attachment_count": h.get("attachment_count"),
                "attachments_ocr": sum(a.get("route") == "scanned_pdf_local_ocr" for a in atts),
                "attachments_skipped": sum(a.get("route") in ("scanned_pdf_too_large_skipped", "scanned_pdf_ocr_empty") for a in atts),
                # GPT ciktisi
                "event_type_gpt": et_raw,
                "event_type": et,
                "is_deal_type": et in DEAL_TYPES,
                "sentiment": g.get("sentiment"),
                "sentiment_score": g.get("sentiment_score"),
                "confidence_score": g.get("confidence_score"),
                "is_low_signal": g.get("is_low_signal"),
                "primary_label": prim.get("label") if prim else None,
                "primary_value": prim.get("value") if prim else None,
                "primary_amount": scalar_amount(prim.get("amount")) if prim else None,
                "primary_unit": prim.get("unit") if prim else None,
                "primary_currency": prim.get("currency") if prim else None,
                "primary_in_main_text": amount_found_in(scalar_amount(prim.get("amount")), text) if prim else None,
                "primary_in_any_text": amount_found_in(scalar_amount(prim.get("amount")), text, att_summaries) if prim else None,
                "counterparty": field_value(fields, "Karşı taraf"),
                "status": field_value(fields, "Durum"),
                "n_extracted_fields": len(fields),
            })
            for f in fields:
                field_rows.append({
                    "kap_id": kid,
                    "label": f.get("label"),
                    "value": f.get("value"),
                    "amount": scalar_amount(f.get("amount")),
                    "amount_raw": json.dumps(f.get("amount"), ensure_ascii=False) if isinstance(f.get("amount"), dict) else None,
                    "unit": f.get("unit"),
                    "currency": f.get("currency"),
                    "is_primary": f.get("is_primary"),
                })

    events = pd.DataFrame(rows).sort_values(["published_at", "ticker"]).reset_index(drop=True)
    events = add_dedup_groups(events)
    return events, pd.DataFrame(field_rows), pd.DataFrame(problems)


def add_dedup_groups(ev):
    """Ayni hisse + ayni bildirim tipi + ayni konu, grubun ilk bildiriminden
    en fazla 3 saat sonra -> ayni olay grubu. (Her gun tekrarlanan pay alim
    satim bildirimleri ayri olay olarak kalsin diye pencere kisa tutuldu.)"""
    ev = ev.copy()
    key = ev["ticker"] + "|" + ev["disclosure_type"] + "|" + ev["subject"].fillna("").str.lower().str.strip()
    ev["dedup_group"] = None
    first = {}
    gid = 0
    for i, (k, ts) in enumerate(zip(key, ev["published_at"])):
        prev = first.get(k)
        if prev is not None and (ts - prev[1]) <= pd.Timedelta(hours=3):
            ev.at[i, "dedup_group"] = prev[0]
        else:
            gid += 1
            ev.at[i, "dedup_group"] = gid
            first[k] = (gid, ts)
    ev["is_first_in_group"] = ~ev.duplicated("dedup_group")
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="append", required=True)
    ap.add_argument("--gpt", action="append", required=True)
    ap.add_argument("--out", default="cikti")
    a = ap.parse_args()
    assert len(a.raw) == len(a.gpt), "--raw ve --gpt ayni sayida olmali"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    events, fields, problems = build(a.raw, a.gpt)
    events.to_csv(out / "events.csv", index=False, encoding="utf-8-sig")
    fields.to_csv(out / "event_fields.csv", index=False, encoding="utf-8-sig")
    problems.to_csv(out / "problems.csv", index=False, encoding="utf-8-sig")
    print(f"{len(events)} olay, {len(fields)} alan, {len(problems)} problem -> {out}/")


if __name__ == "__main__":
    main()
